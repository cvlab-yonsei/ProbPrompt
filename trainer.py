import os
import sys
import math
from timm.utils import accuracy
from torch.distributions.multivariate_normal import MultivariateNormal
import torch
import numpy as np
import random
from collections import OrderedDict
import dataloaders
from torch.utils.data import DataLoader
import learners
from utils import utils_tap
from utils.schedulers import CosineSchedulerIter

class Trainer:

    def __init__(self, args, seed, metric_keys, save_keys, round_id):

        self.seed = seed
        self.round_id = round_id
        self.metric_keys = metric_keys
        self.save_keys = save_keys
        self.log_dir = args.log_dir
        self.batch_size = args.batch_size
        self.workers = args.workers
        
        self.model_top_dir = args.log_dir

        self.top_k = 1
        if args.dataset == 'CIFAR100':
            Dataset = dataloaders.iCIFAR100
            num_classes = 100
        elif args.dataset == 'ImageNet_R':
            Dataset = dataloaders.iIMAGENET_R
            num_classes = 200
        elif args.dataset == 'CUB200':
            Dataset = dataloaders.iCUB200
            num_classes = 200
        else:
            raise ValueError('Dataset not implemented!')

        if args.upper_bound_flag:
            args.other_split_size = num_classes
            args.first_split_size = num_classes

        class_order = np.arange(num_classes).tolist()
        class_order_logits = np.arange(num_classes).tolist()
        if self.seed > 0 and args.rand_split:
            print('=============================================')
            print('Shuffling....')
            print('pre-shuffle:' + str(class_order))
            random.seed(self.seed)
            random.shuffle(class_order)
            print('post-shuffle:' + str(class_order))
            print('=============================================')
        self.tasks = []
        self.tasks_logits = []
        p = 0
        while p < num_classes and (args.max_task == -1 or len(self.tasks) < args.max_task):
            inc = args.other_split_size if p > 0 else args.first_split_size
            self.tasks.append(class_order[p:p+inc])
            self.tasks_logits.append(class_order_logits[p:p+inc])
            p += inc
        self.num_tasks = len(self.tasks)
        self.task_names = [str(i+1) for i in range(self.num_tasks)]

        if args.max_task > 0:
            self.max_task = min(args.max_task, len(self.task_names))
        else:
            self.max_task = len(self.task_names)

        if args.model_name.startswith('vit'):
            resize_imnet = True
        else:
            resize_imnet = False
        train_transform = dataloaders.utils.get_transform(dataset=args.dataset, phase='train', aug=args.train_aug, resize_imnet=resize_imnet)
        test_transform  = dataloaders.utils.get_transform(dataset=args.dataset, phase='test', aug=args.train_aug, resize_imnet=resize_imnet)
        self.train_dataset = Dataset(args.dataroot, train=True, lab = True, tasks=self.tasks,
                            download_flag=True, transform=train_transform, 
                            seed=self.seed, rand_split=args.rand_split, validation=args.validation)
        self.test_dataset  = Dataset(args.dataroot, train=False, tasks=self.tasks,
                                download_flag=False, transform=test_transform, 
                                seed=self.seed, rand_split=args.rand_split, validation=args.validation)

        self.oracle_flag = args.oracle_flag
        self.add_dim = 0

        self.learner_config = {'num_classes': num_classes,
                        'lr': args.lr,
                        'debug_mode': args.debug_mode == 1,
                        'momentum': args.momentum,
                        'weight_decay': args.weight_decay,
                        'schedule': args.schedule,
                        'schedule_type': args.schedule_type,
                        'iter_step': args.iter_step,
                        'model_type': args.model_type,
                        'model_name': args.model_name,
                        'optimizer': args.optimizer,
                        'gpuid': args.gpuid,
                        'memory': args.memory,
                        'temp': args.temp,
                        'out_dim': num_classes,
                        'overwrite': args.overwrite == 1,
                        'DW': args.DW,
                        'batch_size': args.batch_size,
                        'upper_bound_flag': args.upper_bound_flag,
                        'tasks': self.tasks_logits,
                        'top_k': self.top_k,
                        'prompt_param':[self.num_tasks,args.prompt_param],
                        'pretrained_weight': args.pretrained_weight
                        }
        
        if hasattr(args, 'top_k_select'):
            self.learner_config['top_k_select'] = args.top_k_select
            self.learner_config['n_sample_train'] = args.n_sample_train
            self.learner_config['use_mean_during_inference'] = args.use_mean_during_inference
            self.learner_config['alpha'] = args.alpha
            self.learner_config['margin'] = args.margin

            self.learner_config['use_ranking'] = args.use_ranking
            self.learner_config['ranking_coef'] = args.ranking_coef

            self.learner_config['use_var_reg'] = args.use_var_reg
            self.learner_config['var_reg_coef'] = args.var_reg_coef

            self.learner_config['use_kl_to_standard_normal'] = args.use_kl_to_standard_normal
            self.learner_config['kl_to_standard_normal_coef'] = args.kl_to_standard_normal_coef 

            self.learner_config['use_kl_uniform'] = args.use_kl_uniform
            self.learner_config['kl_uniform_coef'] = args.kl_uniform_coef

            self.learner_config['use_diversity'] = args.use_diversity
            self.learner_config['diversity_coef'] = args.diversity_coef

            self.learner_config['use_attraction'] = args.use_attraction
            self.learner_config['attraction_coef'] = args.attraction_coef

            self.learner_config['use_dist_kl'] = args.use_dist_kl
            self.learner_config['dist_kl_coef'] = args.dist_kl_coef

            self.learner_config['use_dist_wasserstein'] = args.use_dist_wasserstein
            self.learner_config['dist_wasserstein_coef'] = args.dist_wasserstein_coef


            self.learner_config['threshold'] = args.threshold
            self.learner_config['tau'] = args.tau
            self.learner_config['snap_momentum'] = args.snap_momentum


        self.learner_type, self.learner_name = args.learner_type, args.learner_name
        self.learner = learners.__dict__[self.learner_type].__dict__[self.learner_name](self.learner_config)

        self.num_classes = num_classes
        self.adaptive_pred = args.adaptive_pred
        self.n_centroids = args.n_centroids
        self.crct_epochs = args.crct_epochs
        self.ca_lr = args.ca_lr
        self.ca_weight_decay = args.ca_weight_decay
        self.ca_batch_size_ratio = args.ca_batch_size_ratio

    def task_eval(self, t_index, local=False, task='acc'):

        val_name = self.task_names[t_index]
        print(f'validation split name (local {local}):', val_name)
        
        self.test_dataset.load_dataset(t_index, train=True)
        test_loader  = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, drop_last=False, num_workers=self.workers)
        if local:
            return self.learner.validation(test_loader, task_in = self.tasks_logits[t_index], task_metric=task)
        else:
            return self.learner.validation(test_loader, task_metric=task)

    def train(self, avg_metrics):
    
        temp_table = {}
        for mkey in self.metric_keys: temp_table[mkey] = []
        temp_dir = self.log_dir + '/temp/'
        if not os.path.exists(temp_dir): os.makedirs(temp_dir)

        for i in range(self.max_task):

            self.current_t_index = i

            train_name = self.task_names[i]
            print('======================', train_name, '=======================')

            task = self.tasks_logits[i]
            if self.oracle_flag:
                self.train_dataset.load_dataset(i, train=False)
                self.learner = learners.__dict__[self.learner_type].__dict__[self.learner_name](self.learner_config)
                self.add_dim += len(task)
            else:
                self.train_dataset.load_dataset(i, train=True)
                self.add_dim = len(task)

            self.learner.model.task_id = i

            self.learner.add_valid_output_dim(self.add_dim)

            self.train_dataset.append_coreset(only=False)

            train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=True, num_workers=int(self.workers))

            if i > 0:
                if self.learner.model.prompt is not None:
                    self.learner.model.prompt.process_task_count()

            self.test_dataset.load_dataset(i, train=False)
            test_loader  = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, drop_last=False, num_workers=self.workers)
            model_save_dir = self.model_top_dir + '/models/repeat-'+str(self.round_id+1)+'/task-'+self.task_names[i]+'/'
            if not os.path.exists(model_save_dir): os.makedirs(model_save_dir)
            avg_train_time, re_train = self.learner.learn_batch(train_loader, self.train_dataset, model_save_dir, test_loader)

            if self.adaptive_pred:
                self._compute_mean(model=self.learner.model, class_mask=self.tasks[i])

                if i > 0:
                    self.train_task_adaptive_prediction(model=self.learner.model, class_mask=self.tasks, task_id=i)

            if re_train:
                self.learner.save_model(model_save_dir)
            
            acc_table = []
            for j in range(i+1):
                acc_table.append(self.task_eval(j))
            temp_table['acc'].append(np.mean(np.asarray(acc_table)))

            if avg_train_time is not None: avg_metrics['time']['global'][i, self.round_id] = avg_train_time

        return avg_metrics 
    
    def summarize_acc(self, acc_dict, acc_table):

        avg_acc_all = acc_dict['global']
        avg_acc_pt = acc_dict['pt']              

        avg_acc_history = [0] * self.max_task
        for i in range(self.max_task):
            train_name = self.task_names[i]
            cls_acc_sum = 0
            for j in range(i+1):
                val_name = self.task_names[j]
                cls_acc_sum += acc_table[val_name][train_name]
                avg_acc_pt[j,i,self.round_id] = acc_table[val_name][train_name]
            avg_acc_history[i] = cls_acc_sum / (i + 1)

        avg_acc_all[:,self.round_id] = avg_acc_history

        return {'global': avg_acc_all,'pt': avg_acc_pt}

    def summarize_fr(self, fr_dict, acc_matrix):

        avg_fr_all = fr_dict['global']

        avg_fr_history = [0] * self.max_task
        for task_id in range(self.max_task):
            if task_id > 0:
                avg_fr_history[task_id] = np.mean((np.max(acc_matrix[:, :task_id], axis=1) - acc_matrix[:, task_id])[:task_id])

        avg_fr_all[:, self.round_id] = avg_fr_history
        return {'global': avg_fr_all}

    def evaluate(self, avg_metrics):

        self.learner = learners.__dict__[self.learner_type].__dict__[self.learner_name](self.learner_config)

        metric_table = {}
        for mkey in self.metric_keys:
            metric_table[mkey] = {}
            
        for i in range(self.max_task):

            if i > 0:
                if self.learner.model.prompt is not None:
                    self.learner.model.prompt.process_task_count()

            model_save_dir = self.model_top_dir + '/models/repeat-'+str(self.round_id+1)+'/task-'+self.task_names[i]+'/'
            self.learner.task_count = i 
            self.learner.add_valid_output_dim(len(self.tasks_logits[i]))
            self.learner.pre_steps()
            self.learner.load_model(model_save_dir)

            self.learner.model.task_id = i

            metric_table['acc'][self.task_names[i]] = OrderedDict()
            for j in range(i+1):
                val_name = self.task_names[j]
                metric_table['acc'][val_name][self.task_names[i]] = self.task_eval(j)
            
        avg_metrics['acc'] = self.summarize_acc(avg_metrics['acc'], metric_table['acc'])
        avg_metrics['fr'] = self.summarize_fr(avg_metrics['fr'], avg_metrics['acc']['pt'][:,:,self.round_id])

        return avg_metrics
    
    @torch.no_grad()
    def _compute_mean(self, model: torch.nn.Module, class_mask=None):
        model.eval()

        for cls_id in class_mask:
            self.train_dataset.load_class(cls_id)
            data_loader_cls = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=False, drop_last=False, num_workers=self.workers) 
            features_per_cls = []
            for i, (inputs, targets, task) in enumerate(data_loader_cls):
                if self.learner.gpu:
                    inputs = inputs.cuda()
                    targets = targets.cuda()
                
                features = model(inputs, return_pre_logits=True)
                features_per_cls.append(features)
            features_per_cls = torch.cat(features_per_cls, dim=0)


            from sklearn.cluster import KMeans
            n_clusters = self.n_centroids
            features_per_cls = features_per_cls.cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters, n_init='auto')
            kmeans.fit(features_per_cls)
            cluster_labels = kmeans.labels_
            cluster_means = []
            cluster_vars = []
            for i in range(n_clusters):
                cluster_data = features_per_cls[cluster_labels == i]
                cluster_mean = torch.tensor(np.mean(cluster_data, axis=0), dtype=torch.float64).to(inputs.device)
                cluster_var = torch.tensor(np.var(cluster_data, axis=0), dtype=torch.float64).to(inputs.device)
                cluster_means.append(cluster_mean)
                cluster_vars.append(cluster_var)
            
            self.learner.cls_mean[cls_id] = cluster_means
            self.learner.cls_cov[cls_id] = cluster_vars

    def train_task_adaptive_prediction(self, model: torch.nn.Module, class_mask=None, task_id=-1):
        model.train()
        run_epochs = self.crct_epochs
        crct_num = 0
        valid_out_dim = self.learner.valid_out_dim
        ca_lr = self.ca_lr
        weight_decay = self.ca_weight_decay
        batch_size = self.batch_size
        param_list = [p for n, p in model.named_parameters() if p.requires_grad and 'prompt' not in n]
        network_params = [{'params': param_list, 'lr': ca_lr, 'weight_decay': weight_decay}]

        optimizer = torch.optim.AdamW(network_params, lr=ca_lr / 10, weight_decay=weight_decay)

        criterion = torch.nn.CrossEntropyLoss()
        if self.learner.gpu:
            criterion = criterion.cuda()

        for i in range(task_id):
            crct_num += len(class_mask[i])

        scheduler_cfg = {
                'base_value': [ca_lr / 10], 
                'final_value': [1e-6], 
                'optimizer': optimizer, 
                'iter_step': crct_num, 
                'n_epochs': run_epochs, 
                'last_epoch': -1, 
                'warmup_epochs': 0, 
                'start_warmup_value': 0, 
                'freeze_iters': 0
            }
        scheduler = CosineSchedulerIter(**scheduler_cfg)

        for epoch in range(run_epochs):

            sampled_data = []
            sampled_label = []
            num_sampled_pcls = int(batch_size * self.ca_batch_size_ratio)

            metric_logger = utils_tap.MetricLogger(delimiter="  ")
            metric_logger.add_meter('Lr', utils_tap.SmoothedValue(window_size=1, fmt='{value:.6f}'))
            metric_logger.add_meter('Loss', utils_tap.SmoothedValue(window_size=1, fmt='{value:.4f}'))

            for i in range(task_id + 1):
                for c_id in class_mask[i]:
                    mapped_c_id = self.train_dataset.class_mapping[c_id]
                    for cluster in range(len(self.learner.cls_mean[c_id])):
                        mean = self.learner.cls_mean[c_id][cluster]
                        var = self.learner.cls_cov[c_id][cluster]
                        if var.mean() == 0:
                            continue
                        m = MultivariateNormal(mean.float(), (torch.diag(var) + 1e-4 * torch.eye(mean.shape[0]).to(mean.device)).float())
                        sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))
                        sampled_data.append(sampled_data_single)
                        sampled_label.extend([mapped_c_id] * num_sampled_pcls)

            sampled_data = torch.cat(sampled_data, dim=0).float().cuda()
            sampled_label = torch.tensor(sampled_label).long().to(sampled_data.device)

            inputs = sampled_data
            targets = sampled_label

            sf_indexes = torch.randperm(inputs.size(0))
            inputs = inputs[sf_indexes]
            targets = targets[sf_indexes]

            for _iter in range(crct_num):
                inp = inputs[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                tgt = targets[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]

                logits = model.forward_fc(inp)

                logits = logits[:,:valid_out_dim]

                loss = criterion(logits, tgt)
                acc1, acc5 = accuracy(logits, tgt, topk=(1, 5))

                if not math.isfinite(loss.item()):
                    print("Loss is {}, stopping training".format(loss.item()))
                    sys.exit(1)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                metric_logger.update(Loss=loss.item())
                metric_logger.update(Lr=optimizer.param_groups[0]["lr"])
                metric_logger.meters['Acc@1'].update(acc1.item(), n=inp.shape[0])
                metric_logger.meters['Acc@5'].update(acc5.item(), n=inp.shape[0])

            print("Averaged stats:", metric_logger)

