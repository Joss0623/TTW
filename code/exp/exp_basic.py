import os
import torch
import numpy as np


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None
    
    def _acquire_device(self):
        if self.args.use_gpu:
            if self.args.use_multi_gpu:
                self.device = torch.device(f'cuda:{self.args.device_ids[0]}') 
                print(f'Use multiple GPUs: {self.args.devices}')
            else:
                self.device = torch.device(f'cuda:{self.args.gpu}')
                print(f'Use single GPU: cuda:{self.args.gpu}')
        else:
            self.device = torch.device('cpu')
            print('Use CPU')

        return self.device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
