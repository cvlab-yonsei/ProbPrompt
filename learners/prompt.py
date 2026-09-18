from __future__ import print_function
import torch
import models
from .default import NormalNN
from utils.schedulers import CosineSchedule, CosineSchedulerIter

class Prompt(NormalNN):

    def __init__(self, learner_config):
        self.prompt_param = learner_config['prompt_param']
        self.learner_config = learner_config
        super(Prompt, self).__init__(learner_config)


    def update_model(self, inputs, targets):

        logits, prompt_loss = self.model(inputs, train=True)
        logits = logits[:,:self.valid_out_dim]

        logits[:,:self.last_valid_out_dim] = -float('inf')
        total_loss = self.criterion(logits, targets.long())

        total_loss = total_loss + prompt_loss.sum()


        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return total_loss.detach(), logits

    def init_optimizer(self):

        base_params = list(self.model.prompt.parameters())
        base_fc_params = list(self.model.last.parameters())
        base_params = {'params': base_params, 'lr': self.config['lr']*5, 'weight_decay': self.config['weight_decay']}
        base_fc_params = {'params': base_fc_params, 'lr': self.config['lr'], 'weight_decay': self.config['weight_decay']} 
        optimizer_arg = [base_params, base_fc_params]

        self.optimizer = torch.optim.__dict__[self.config['optimizer']](optimizer_arg)
        
        if self.schedule_type == 'cosine':
            self.scheduler = CosineSchedule(self.optimizer, K=self.schedule[-1])
        elif self.schedule_type == 'decay':
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=self.schedule, gamma=0.1)
        elif self.schedule_type == 'coswm':
            scheduler_cfg = {
                'base_value': [self.config['lr']*5, self.config['lr']], 
                'final_value': [1e-6, 1e-6], 
                'optimizer': self.optimizer, 
                'iter_step': self.config['iter_step'], 
                'n_epochs': self.config['schedule'][-1], 
                'last_epoch': -1, 
                'warmup_epochs': self.config['schedule'][1], 
                'start_warmup_value': 0, 
                'freeze_iters': self.config['schedule'][0]
            }
            self.scheduler = CosineSchedulerIter(**scheduler_cfg)

    def create_model(self):
        pass

class ProbabilisticPrompt(Prompt):

    def __init__(self, learner_config):
        super(ProbabilisticPrompt, self).__init__(learner_config)

    def update_model(self, inputs, targets):
        loss, logits = super(ProbabilisticPrompt, self).update_model(inputs, targets)
        self.model.prompt.save_prompt_snapshot()
        return loss, logits

    def create_model(self):
        cfg = self.config
        model = models.__dict__[cfg['model_type']].__dict__[cfg['model_name']](out_dim=self.out_dim, 
                                                                               prompt_flag = 'prob',
                                                                               prompt_param=self.prompt_param,
                                                                               pretrained=cfg['pretrained_weight'],
                                                                               config=cfg)
        return model
