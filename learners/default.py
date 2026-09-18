from __future__ import print_function
import torch
import torch.nn as nn
import models
from utils.metric import accuracy, AverageMeter, Timer
import numpy as np
from utils.schedulers import CosineSchedule

class NormalNN(nn.Module):
    '''
    Normal Neural Network with SGD for classification
    '''
    def __init__(self, learner_config):

        super(NormalNN, self).__init__()
        self.log = print
        self.config = learner_config
        self.out_dim = learner_config['out_dim']
        self.model = self.create_model()
        self.reset_optimizer = True
        self.overwrite = learner_config['overwrite']
        self.batch_size = learner_config['batch_size']
        self.tasks = learner_config['tasks']
        self.top_k = learner_config['top_k']

        self.memory_size = self.config['memory']
        self.task_count = 0

        self.dw = self.config['DW']
        if self.memory_size <= 0:
            self.dw = False

        self.criterion_fn = nn.CrossEntropyLoss(reduction='none')
        
        if learner_config['gpuid'][0] >= 0:
            self.cuda()
            self.gpu = True
        else:
            self.gpu = False
        
        self.last_valid_out_dim = 0 

        self.valid_out_dim = 0

        self.schedule_type = self.config['schedule_type']
        self.schedule = self.config['schedule']

        self.init_optimizer()

        self.cls_mean = dict()
        self.cls_cov = dict()


    def learn_batch(self, train_loader, train_dataset, model_save_dir, val_loader=None):
        
        need_train = True
        if not self.overwrite:
            try:
                self.load_model(model_save_dir)
                need_train = False
            except:
                pass

        if self.reset_optimizer:
            self.log('Optimizer is reset!')
            self.init_optimizer()
        if need_train:
            
            self.data_weighting(train_dataset)
            losses = AverageMeter()
            acc = AverageMeter()
            batch_time = AverageMeter()
            batch_timer = Timer()
            if self.schedule_type == 'coswm':
                for epoch in range(self.config['schedule'][-1]):
                    self.epoch=epoch
                    
                    batch_timer.tic()
                    for i, (x, y, task)  in enumerate(train_loader):

                        self.model.train()

                        if self.gpu:
                            x = x.cuda()
                            y = y.cuda()
                        

                        loss, output= self.update_model(x, y)
                        self.scheduler.step()

                        self.model.prompt.save_prompt_snapshot_momentum()

                        batch_time.update(batch_timer.toc())  
                        batch_timer.tic()
                        
                        y = y.detach()
                        accumulate_acc(output, y, task, acc, topk=(self.top_k,))
                        losses.update(loss,  y.size(0)) 
                        batch_timer.tic()
                    

                    self.log('Epoch:{epoch:.0f}/{total:.0f}'.format(epoch=self.epoch+1,total=self.config['schedule'][-1]))
                    self.log(' * Loss {loss.avg:.3f} | Train Acc {acc.avg:.3f}'.format(loss=losses,acc=acc))

                    losses = AverageMeter()
                    acc = AverageMeter()

                    
            else:    
                for epoch in range(self.config['schedule'][-1]):
                    self.epoch=epoch

                    if epoch > 0: self.scheduler.step()
                    batch_timer.tic()
                    for i, (x, y, task)  in enumerate(train_loader):

                        self.model.train()

                        if self.gpu:
                            x = x.cuda()
                            y = y.cuda()
                        
                        loss, output= self.update_model(x, y)

                        self.model.prompt.save_prompt_snapshot_momentum()

                        batch_time.update(batch_timer.toc())  
                        batch_timer.tic()
                        
                        y = y.detach()
                        accumulate_acc(output, y, task, acc, topk=(self.top_k,))
                        losses.update(loss,  y.size(0)) 
                        batch_timer.tic()

                    self.log('Epoch:{epoch:.0f}/{total:.0f}'.format(epoch=self.epoch+1,total=self.config['schedule'][-1]))
                    self.log(' * Loss {loss.avg:.3f} | Train Acc {acc.avg:.3f}'.format(loss=losses,acc=acc))

                    losses = AverageMeter()
                    acc = AverageMeter()


        self.model.eval()

        self.last_valid_out_dim = self.valid_out_dim
        self.first_task = False

        self.task_count += 1
        if self.memory_size > 0:
            train_dataset.update_coreset(self.memory_size, np.arange(self.last_valid_out_dim))

        try:
            return batch_time.avg, need_train
        except:
            return None, need_train

    def criterion(self, logits, targets, data_weights):
        loss_supervised = (self.criterion_fn(logits, targets.long()) * data_weights).mean()
        return loss_supervised 

    def update_model(self, inputs, targets, target_scores = None, dw_force = None, kd_index = None):
        
        dw_cls = self.dw_k[-1 * torch.ones(targets.size()).long()]
        logits = self.forward(inputs)
        total_loss = self.criterion(logits, targets.long(), dw_cls)

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        return total_loss.detach(), logits

    def validation(self, dataloader, model=None, task_in = None, task_metric='acc',  verbal = True, task_global=False):

        if model is None:
            model = self.model

        batch_timer = Timer()
        acc = AverageMeter()
        batch_timer.tic()

        orig_mode = model.training
        model.eval()
        for i, (input, target, task) in enumerate(dataloader):

            if self.gpu:
                with torch.no_grad():
                    input = input.cuda()
                    target = target.cuda()
            if task_in is None:
                with torch.no_grad():
                    output = model.forward(input)[:, :self.valid_out_dim]
                acc = accumulate_acc(output, target, task, acc, topk=(self.top_k,))
            else:
                mask = target >= min(task_in) 
                mask_ind = mask.nonzero().view(-1) 
                input, target = input[mask_ind], target[mask_ind]

                mask = target <= max(task_in)
                mask_ind = mask.nonzero().view(-1) 
                input, target = input[mask_ind], target[mask_ind]
                
                if len(target) > 1:
                    if task_global:
                        with torch.no_grad():
                            output = model.forward(input)[:, :self.valid_out_dim]
                        acc = accumulate_acc(output, target, task, acc, topk=(self.top_k,))
                    else:
                        with torch.no_grad():
                            output = model.forward(input)[:, task_in]
                        acc = accumulate_acc(output, target-min(task_in), task, acc, topk=(self.top_k,))
            
        model.train(orig_mode)

        if verbal:
            self.log(' * Val Acc {acc.avg:.3f}, Total time {time:.2f}'
                    .format(acc=acc, time=batch_timer.toc()))
        return acc.avg


    def data_weighting(self, dataset, num_seen=None):
        self.dw_k = torch.tensor(np.ones(self.valid_out_dim + 1, dtype=np.float32))
        if self.cuda:
            self.dw_k = self.dw_k.cuda()

    def save_model(self, filename):
        model_state = self.model.state_dict()
        for key in model_state.keys():
            model_state[key] = model_state[key].cpu()
        self.log('=> Saving class model to:', filename)
        torch.save(model_state, filename + 'class.pth')
        self.log('=> Save Done')

    def load_model(self, filename):
        state_dict = torch.load(filename + 'class.pth')
        self.model.load_state_dict(state_dict)
        self.log('=> Load Done from {}'.format(filename))
        if self.gpu:
            self.model = self.model.cuda()
        self.model.eval()

    def init_optimizer(self):

        optimizer_arg = {'params':self.model.parameters(),
                         'lr':self.config['lr'],
                         'weight_decay':self.config['weight_decay']}
        if self.config['optimizer'] in ['SGD','RMSprop']:
            optimizer_arg['momentum'] = self.config['momentum']
        elif self.config['optimizer'] in ['Rprop']:
            optimizer_arg.pop('weight_decay')
        elif self.config['optimizer'] == 'amsgrad':
            optimizer_arg['amsgrad'] = True
            self.config['optimizer'] = 'Adam'
        elif self.config['optimizer'] == 'Adam':
            optimizer_arg['betas'] = (self.config['momentum'],0.999)

        self.optimizer = torch.optim.__dict__[self.config['optimizer']](**optimizer_arg)
        
        if self.schedule_type == 'cosine':
            self.scheduler = CosineSchedule(self.optimizer, K=self.schedule[-1])
        elif self.schedule_type == 'decay':
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=self.schedule, gamma=0.1)

    def create_model(self):
        cfg = self.config

        model = models.__dict__[cfg['model_type']].__dict__[cfg['model_name']](out_dim=self.out_dim)

        return model

    def forward(self, x):
        return self.model.forward(x)[:, :self.valid_out_dim]

    def add_valid_output_dim(self, dim=0):
        self.log('Incremental class: Old valid output dimension:', self.valid_out_dim)
        self.valid_out_dim += dim
        self.log('Incremental class: New Valid output dimension:', self.valid_out_dim)
        return self.valid_out_dim

    def cuda(self):
        torch.cuda.set_device(self.config['gpuid'][0])
        self.model = self.model.cuda()
        self.criterion_fn = self.criterion_fn.cuda()
        return self

    def pre_steps(self):
        pass

def weight_reset(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        m.reset_parameters()

def accumulate_acc(output, target, task, meter, topk):
    meter.update(accuracy(output, target, topk), len(target))
    return meter

