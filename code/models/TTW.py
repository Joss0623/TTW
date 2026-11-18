import torch
import torch.nn as nn
from layers import WCC_Combiner


class RecurrentPattern(torch.nn.Module):
    """
    From the author:
    # We sincerely thank CycleNet for their valuable contribution. 
    # The updated implementation adopts index-based arithmetic with modular operations to efficiently retrieve cyclic segments in a single step. 
    # Compared to the original loop-based method that manually rolls and repeats the data, this version significantly boosts speed—achieving a 2x to 3x acceleration. 
    """
    def __init__(self, pattern_len, channel_size):
        super(RecurrentPattern, self).__init__()
        self.pattern_len = pattern_len
        self.channel_size = channel_size
        self.data = torch.nn.Parameter(torch.zeros(pattern_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.pattern_len    
        return self.data[gather_index.long()]


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.pattern_len = configs.pattern #basic
        self.model_type = configs.model_type
        self.d_model = configs.d_model
        self.use_revin = configs.use_revin
        self.cycle_pattern = configs.cycle_pattern
        self.pattern_num = configs.pattern_nums
        self.hidden_dim = configs.batch_size
        self.wccnet = WCC_Combiner.WCCNet(hidden_dim = self.hidden_dim, S = self.pattern_num)

        self.patternQueue = RecurrentPattern(pattern_len=self.pattern_len, channel_size=self.enc_in)

        assert self.model_type in ['linear', 'mlp']
        if self.model_type == 'linear':
            self.model = nn.Linear(self.seq_len, self.pred_len)
        elif self.model_type == 'mlp':
            self.model = nn.Sequential(
                nn.Linear(self.seq_len, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.pred_len)
            )

    def forward(self, x, x_mark):
       # x: (batch_size, seq_len, enc_in), pattern_index: (batch_size,)

        if self.cycle_pattern == 'daily':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len  
            pattern_index_daily = pattern_index_daily[:, -1]  # from CycleNet data_loader.py: \"cycle_index = torch.tensor(self.cycle_index[s_end])\"
            # instance norm
            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)

            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
            # remove the pattern of the input data
            x1 = x - self.patternQueue(pattern_index_daily, self.seq_len)
            # forecasting with channel independence (parameters-sharing)
            y1 = self.model(x1.permute(0, 2, 1)).permute(0, 2, 1)

            pattern_daily = self.patternQueue(pattern_index_daily, self.seq_len)
            pattern = self.patternQueue((pattern_index_daily + self.seq_len) % self.pattern_len, self.pred_len)

            # Initialize empty lists to store per‑channel intermediate variables
            reconstructed_signal_list = []
            weights_list = []
            current_error_list = []
            pred_error_pattern_list = []
            pattern_list = []

            # Iterate over each channel
            for i in range(x.shape[2]):
                # Get the current channel's pred, y1, and error
                current_pred = pred[:, :, i]  # Shape [B, L]
                error = x1[:, :, i]
                current_error = y1[:, :, i]  # Shape [B, L]
                current_pattern = pattern[:, :, i]  # Shape [B, L]

                current_error_list.append(error)
                pattern_list.append(pattern_daily[:, :, i])
                                                 
                # Compute reconstructed signal and weights for current channel via WCC
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error.unsqueeze(-1), current_pattern.unsqueeze(-1), S=self.pattern_num)
                # weights = torch.full((current_error.size(0), current_error.size(1), self.pattern_num+2), 1 / (self.pattern_num + 2))
                pred_error_pattern = torch.cat(
                    [current_pred.unsqueeze(-1), current_error.unsqueeze(-1), current_pattern.unsqueeze(-1)],
                    dim=2
                )

                weights_avg = torch.mean(weights, dim=1)  # [B, 3]
                # Take mean across the time dimension—weight optimization is time‑independent
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)

                # Compute reconstructed signal
                device = pred_error_pattern.device  # Get the device of weights_avg to ensure all tensors are on the same device
                weights_avg = weights_avg.to(device)
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # Sum along the channel dimension
                weights = torch.unique(weights_avg, dim=1)  # Keep unique samples along the time dimension
                weights_list.append(weights.squeeze(1))  # Remove the second dimension to get shape [B, 1+S+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1))

                # Concatenate intermediates of each channel to obtain [B, L, enc_in]
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights = torch.cat(weights_list, dim=1)
                patterns = pattern_list
                error = current_error_list
                pred_error_perio = torch.cat(pred_error_pattern_list, dim=2)

            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean

        # The following branch illustrates behavior for different time index combinations,
        # dictated by the `cycle_pattern` parameter.       
        elif self.cycle_pattern == 'daily+weekly':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len * 7
            pattern_index_daily = pattern_index_daily[:, -1]
            pattern_index_weekly = x_mark[..., 1] * 7  
            pattern_index_weekly = pattern_index_weekly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_weekly  

            # instance norm
            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)
        
            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)

            x1 = x - self.patternQueue(pattern_index_daily, self.seq_len) # remove the pattern of the input data
            y1 = self.model(x1.permute(0, 2, 1)).permute(0, 2, 1)
            x2 = x - self.patternQueue(pattern_index_weekly, self.seq_len)
            y2 = self.model(x2.permute(0, 2, 1)).permute(0, 2, 1)

            # Save patternQueue outputs as intermediate variables
            pattern_daily = self.patternQueue(pattern_index_daily, self.seq_len)
            pattern_weekly = self.patternQueue(pattern_index_weekly, self.seq_len)

            pattern = self.patternQueue((pattern_index + self.seq_len) % self.pattern_len, self.pred_len)
            
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = []  # List to store the intermediate pattern values

            for i in range(x.shape[2]):
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x2[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y2[:, :, i]], dim=2)
                current_pattern = pattern[:, :, i] 
        
                current_error_list.append(error)
                # Append patterns to the pattern_list
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_weekly[:, :, i]], dim=2))

                
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), S = self.pattern_num)
                #weights = torch.full((current_error.size(0), current_error.size(1), self.pattern_num+2), 1 / (self.pattern_num + 2))
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1),], dim=2)  
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 3]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  
                
                device = pred_error_pattern.device  
                weights_avg = weights_avg.to(device)
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  
                weights = torch.unique(weights_avg, dim=1) 
                weights_list.append(weights.squeeze(1)) #[B, 1+S+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 

                # Concatenate intermediates of each channel to obtain [B, L, enc_in]
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights=torch.cat(weights_list, dim=1)
                patterns = torch.cat(pattern_list, dim=2)
                error=torch.cat(current_error_list, dim=2)
                pred_error_perio=torch.cat(pred_error_pattern_list, dim=2)
            
            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean

        elif self.cycle_pattern == 'daily+monthly':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len * 30
            pattern_index_daily = pattern_index_daily[:, -1]
            pattern_index_monthly = x_mark[..., 2] * 30  
            pattern_index_monthly = pattern_index_monthly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_monthly 

            # instance norm
            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)
        
            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)

            x1 = x - self.patternQueue(pattern_index_daily, self.seq_len) # remove the pattern of the input data
            y1 = self.model(x1.permute(0, 2, 1)).permute(0, 2, 1)
            x3 = x - self.patternQueue(pattern_index_monthly, self.seq_len) # remove the pattern of the input data
            y3 = self.model(x3.permute(0, 2, 1)).permute(0, 2, 1)

            pattern_daily = self.patternQueue(pattern_index_daily, self.seq_len)
            pattern_monthly = self.patternQueue(pattern_index_monthly, self.seq_len)

            pattern = self.patternQueue((pattern_index + self.seq_len) % self.pattern_len, self.pred_len)
            
           
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = [] 

            
            for i in range(x.shape[2]):
            
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x3[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y3[:, :, i]], dim=2)
                current_pattern = pattern[:, :, i] # 形状 [B, L]
        
                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_monthly[:, :, i]], dim=2))
                
              
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), S = self.pattern_num)
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1)], dim=2)
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 1+S+1]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  
                
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  
                weights = torch.unique(weights_avg, dim=1) 
                weights_list.append(weights.squeeze(1)) #[B, 1+S+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights=torch.cat(weights_list, dim=1)
                patterns = torch.cat(pattern_list, dim=2)
                error=torch.cat(current_error_list, dim=2)
                pred_error_perio=torch.cat(pred_error_pattern_list, dim=2)
            
            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean

        elif self.cycle_pattern == 'daily+yearly':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len * 366
            pattern_index_daily = pattern_index_daily[:, -1]
            pattern_index_yearly = x_mark[..., 3] * 366  
            pattern_index_yearly = pattern_index_yearly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_yearly 

            # instance norm
            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)
        
            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
            x1 = x - self.patternQueue(pattern_index_daily, self.seq_len) # remove the pattern of the input data
            y1 = self.model(x1.permute(0, 2, 1)).permute(0, 2, 1)
            x4 = x - self.patternQueue(pattern_index_yearly, self.seq_len) # remove the pattern of the input data
            y4 = self.model(x4.permute(0, 2, 1)).permute(0, 2, 1)

            pattern_daily = self.patternQueue(pattern_index_daily, self.seq_len)
            pattern_yearly = self.patternQueue(pattern_index_yearly, self.seq_len)

            pattern = self.patternQueue((pattern_index + self.seq_len) % self.pattern_len, self.pred_len)
            
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = []  # List to store the intermediate pattern values

            # print(y1.shape)
            for i in range(x.shape[2]):
         
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x4[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y4[:, :, i]], dim=2)
                current_pattern = pattern[:, :, i] # 形状 [B, L]
        
                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_yearly[:, :, i]], dim=2))
                
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), S = self.pattern_num)
                # weights = torch.full((current_error.size(0), current_error.size(1), self.pattern_num+2), 1 / (self.pattern_num + 2))
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1),], dim=2)  
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 3]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  
                
                device = pred_error_pattern.device 
                weights_avg = weights_avg.to(device)
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2) 
                weights = torch.unique(weights_avg, dim=1) 
                weights_list.append(weights.squeeze(1)) 
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights=torch.cat(weights_list, dim=1)
                patterns = torch.cat(pattern_list, dim=2)
                error=torch.cat(current_error_list, dim=2)
                pred_error_perio=torch.cat(pred_error_pattern_list, dim=2)
            
            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean

        elif self.cycle_pattern == 'daily+weekly+monthly':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len * 30
            pattern_index_daily = pattern_index_daily[:, -1]
            pattern_index_weekly = x_mark[..., 1] * 7  
            pattern_index_weekly = pattern_index_weekly[:, -1]
            pattern_index_monthly = x_mark[..., 2] * 30  
            pattern_index_monthly = pattern_index_monthly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_weekly +pattern_index_monthly 

            # instance norm
            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)
        
            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
            x1 = x - self.patternQueue(pattern_index_daily, self.seq_len) # remove the pattern of the input data
            y1 = self.model(x1.permute(0, 2, 1)).permute(0, 2, 1)
            x2 = x - self.patternQueue(pattern_index_weekly, self.seq_len)
            y2 = self.model(x2.permute(0, 2, 1)).permute(0, 2, 1)
            x3 = x - self.patternQueue(pattern_index_monthly, self.seq_len) # remove the pattern of the input data
            y3 = self.model(x3.permute(0, 2, 1)).permute(0, 2, 1)

            # Save patternQueue outputs as intermediate variables
            pattern_daily = self.patternQueue(pattern_index_daily, self.seq_len)
            pattern_weekly = self.patternQueue(pattern_index_weekly, self.seq_len)
            pattern_monthly = self.patternQueue(pattern_index_monthly, self.seq_len)

            pattern = self.patternQueue((pattern_index + self.seq_len) % self.pattern_len, self.pred_len)
            
            reconstructed_signal_list = []
            weights_list = []
            current_error_list = []
            pred_error_pattern_list = []
            pattern_list = []

           
            for i in range(x.shape[2]):
           
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x2[:, :, i], x3[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y2[:, :, i], y3[:, :, i]], dim=2)
                current_pattern = pattern[:, :, i] 
        
                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_weekly[:, :, i], pattern_monthly[:, :, i]], dim=2))

                
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), S = self.pattern_num)
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1)], dim=2)
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 1+S+1]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  
                
               
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2) 
                weights = torch.unique(weights_avg, dim=1) 
                weights_list.append(weights.squeeze(1)) 
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
        
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights=torch.cat(weights_list, dim=1)
                patterns = torch.cat(pattern_list, dim=2)
                error=torch.cat(current_error_list, dim=2)
                pred_error_perio=torch.cat(pred_error_pattern_list, dim=2)
            
            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean

        elif self.cycle_pattern == 'daily+weekly+yearly':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len * 366
            pattern_index_daily = pattern_index_daily[:, -1]
            pattern_index_weekly = x_mark[..., 1] * 7 
            pattern_index_weekly = pattern_index_weekly[:, -1]
            pattern_index_yearly = x_mark[..., 3] * 366 
            pattern_index_yearly = pattern_index_yearly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_weekly + pattern_index_yearly 

            # instance norm
            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)
        
            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
            x1 = x - self.patternQueue(pattern_index_daily, self.seq_len) # remove the pattern of the input data
            y1 = self.model(x1.permute(0, 2, 1)).permute(0, 2, 1)
            x2 = x - self.patternQueue(pattern_index_weekly, self.seq_len)
            y2 = self.model(x2.permute(0, 2, 1)).permute(0, 2, 1)
            x4 = x - self.patternQueue(pattern_index_yearly, self.seq_len) # remove the pattern of the input data
            y4 = self.model(x4.permute(0, 2, 1)).permute(0, 2, 1)

            # Save patternQueue outputs as intermediate variables
            pattern_daily = self.patternQueue(pattern_index_daily, self.seq_len)
            pattern_weekly = self.patternQueue(pattern_index_weekly, self.seq_len)
            pattern_yearly = self.patternQueue(pattern_index_yearly, self.seq_len)

            pattern = self.patternQueue((pattern_index + self.seq_len) % self.pattern_len, self.pred_len)
            
            
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = [] 

            # print(y1.shape)
           
            for i in range(x.shape[2]):
            
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x2[:, :, i], x4[:, :, i]], dim=2)#
                current_error = torch.stack([y1[:, :, i], y2[:, :, i], y4[:, :, i]], dim=2)
                current_pattern = pattern[:, :, i] 
        
                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_weekly[:, :, i], pattern_yearly[:, :, i]], dim=2))

                
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), S = self.pattern_num)
                # weights = torch.full((current_error.size(0), current_error.size(1), self.pattern_num+2), 1 / (self.pattern_num + 2))
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1),], dim=2)  
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 3]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  
                
   
                device = pred_error_pattern.device  
                weights_avg = weights_avg.to(device)
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  
                weights = torch.unique(weights_avg, dim=1) 
                weights_list.append(weights) 
                pred_error_pattern_list.append(pred_error_pattern.unsqueeze(-1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 

               
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights=torch.cat(weights_list, dim=1)
                patterns = torch.cat(pattern_list, dim=2)
                error=torch.cat(current_error_list, dim=2)
                pred_error_perio=torch.cat(pred_error_pattern_list, dim=2)

            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean

        
        elif self.cycle_pattern == 'daily+monthly+yearly':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len * 366
            pattern_index_daily = pattern_index_daily[:, -1]
            pattern_index_monthly = x_mark[..., 2] * 31  
            pattern_index_monthly = pattern_index_monthly[:, -1]
            pattern_index_yearly = x_mark[..., 3] * 366  
            pattern_index_yearly = pattern_index_yearly[:, -1]
            pattern_index = pattern_index_daily  + pattern_index_monthly + pattern_index_yearly 

            # instance norm
            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)
        
            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
            x1 = x - self.patternQueue(pattern_index_daily, self.seq_len) # remove the pattern of the input data
            y1 = self.model(x1.permute(0, 2, 1)).permute(0, 2, 1)
            x3 = x - self.patternQueue(pattern_index_monthly, self.seq_len) # remove the pattern of the input data
            y3 = self.model(x3.permute(0, 2, 1)).permute(0, 2, 1)
            x4 = x - self.patternQueue(pattern_index_yearly, self.seq_len) # remove the pattern of the input data
            y4 = self.model(x4.permute(0, 2, 1)).permute(0, 2, 1)

            pattern_daily = self.patternQueue(pattern_index_daily, self.seq_len)
            pattern_monthly = self.patternQueue(pattern_index_monthly, self.seq_len)
            pattern_yearly = self.patternQueue(pattern_index_yearly, self.seq_len)

            pattern = self.patternQueue((pattern_index + self.seq_len) % self.pattern_len, self.pred_len)
            
           
            reconstructed_signal_list = []
            weights_list = []
            current_error_list = []
            pred_error_pattern_list = []
            pattern_list = []  # List to store the intermediate pattern values

            # print(y1.shape)
            for i in range(x.shape[2]):
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x3[:, :, i], x4[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y3[:, :, i], y4[:, :, i]], dim=2)
                current_pattern = pattern[:, :, i] 

                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_monthly[:, :, i], pattern_yearly[:, :, i]], dim=2))

                
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), S = self.pattern_num)
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1)], dim=2)
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 1+S+1]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  
                
             
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2) 
                weights = torch.unique(weights_avg, dim=1) 
                weights_list.append(weights.squeeze(1)) 
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
               
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights=torch.cat(weights_list, dim=1)
                patterns = torch.cat(pattern_list, dim=2)
                error=torch.cat(current_error_list, dim=2)
                pred_error_perio=torch.cat(pred_error_pattern_list, dim=2)
            
            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean

        elif self.cycle_pattern == 'daily+weekly+monthly+yearly':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len * 366
            pattern_index_daily = pattern_index_daily[:, -1]
            pattern_index_weekly = x_mark[..., 1] * 7  
            pattern_index_weekly = pattern_index_weekly[:, -1]
            pattern_index_monthly = x_mark[..., 2] * 31 
            pattern_index_monthly = pattern_index_monthly[:, -1]
            pattern_index_yearly = x_mark[..., 3] * 366 
            pattern_index_yearly = pattern_index_yearly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_weekly + pattern_index_monthly + pattern_index_yearly

            # instance norm
            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)
        
            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
            x1 = x - self.patternQueue(pattern_index_daily, self.seq_len) # remove the pattern of the input data
            y1 = self.model(x1.permute(0, 2, 1)).permute(0, 2, 1)
            x2 = x - self.patternQueue(pattern_index_weekly, self.seq_len)
            y2 = self.model(x2.permute(0, 2, 1)).permute(0, 2, 1)
            x3 = x - self.patternQueue(pattern_index_monthly, self.seq_len) # remove the pattern of the input data
            y3 = self.model(x3.permute(0, 2, 1)).permute(0, 2, 1)
            x4 = x - self.patternQueue(pattern_index_yearly, self.seq_len) # remove the pattern of the input data
            y4 = self.model(x4.permute(0, 2, 1)).permute(0, 2, 1)

            # Save patternQueue outputs as intermediate variables
            pattern_daily = self.patternQueue(pattern_index_daily, self.seq_len)
            pattern_weekly = self.patternQueue(pattern_index_weekly, self.seq_len)
            pattern_monthly = self.patternQueue(pattern_index_monthly, self.seq_len)
            pattern_yearly = self.patternQueue(pattern_index_yearly, self.seq_len)

            pattern = self.patternQueue((pattern_index + self.seq_len) % self.pattern_len, self.pred_len)

            # Initialize lists to store intermediate variables
            reconstructed_signal_list = []
            weights_list = []
            current_error_list = []
            pred_error_pattern_list = []
            pattern_list = []  # List to store the intermediate pattern values
            
          
            for i in range(x.shape[2]):
            
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x2[:, :, i], x3[:, :, i], x4[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y2[:, :, i], y3[:, :, i], y4[:, :, i]], dim=2)
                current_pattern = pattern[:, :, i] 
                
                current_error_list.append(error)
                # Append patterns to the pattern_list
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_weekly[:, :, i], pattern_monthly[:, :, i], pattern_yearly[:, :, i]], dim=2))
    
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), S = self.pattern_num)
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1)], dim=2)
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 1+S+1]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  
                
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  
                weights = torch.unique(weights_avg, dim=1)
                weights_list.append(weights.squeeze(1)) 
                pred_error_pattern_list.append(pred_error_pattern)
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights=torch.cat(weights_list, dim=1)
                patterns = torch.cat(pattern_list, dim=2)
                error=torch.cat(current_error_list, dim=2)
                pred_error_perio=torch.cat(pred_error_pattern_list, dim=2)
            
            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean

        else:
            raise Exception("please specify timestamps_related_pattern")

        return y, weights, patterns, error, pred_error_perio
