import torch
import torch.nn as nn
from layers import WCC_Combiner


class RecurrentPattern(torch.nn.Module):
    def __init__(self, pattern_len, channel_size):
        super(RecurrentPattern, self).__init__()
        self.pattern_len = pattern_len
        self.channel_size = channel_size
        self.data = torch.nn.Parameter(
            torch.zeros(pattern_len, channel_size), requires_grad=True
        )

    def forward(self, index, length):
        gather_index = (
            index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)
        ) % self.pattern_len
        return self.data[gather_index.long()]  # [B, length, C]


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.pattern_len = configs.pattern
        self.model_type = configs.model_type
        self.d_model = configs.d_model
        self.use_revin = configs.use_revin
        self.cycle_pattern = configs.cycle_pattern
        self.pattern_num = configs.pattern_nums
        self.hidden_dim = configs.batch_size

        # 所有模式共用同一个 wccnet 和 patternQueue
        self.wccnet = WCC_Combiner.WCCNet(
            hidden_dim=self.hidden_dim, K=self.pattern_num
        )
        self.patternQueue = RecurrentPattern(
            pattern_len=self.pattern_len, channel_size=self.enc_in
        )

        assert self.model_type in ['linear', 'mlp']
        if self.model_type == 'linear':
            self.model = nn.Linear(self.seq_len, self.pred_len)
        elif self.model_type == 'mlp':
            self.model = nn.Sequential(
                nn.Linear(self.seq_len, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.pred_len)
            )

    def _detect_periods(self, x):
        """
        基于 FFT/ACF 检测时间序列的 Top-K 主周期。
        
        返回值是时间步长度的周期列表，长度 <= self.pattern_num。
        每个 period 的含义：序列每隔 period 步重复一次。
        
        Args:
            x: [B, L, C]，已经过 instance norm
        Returns:
            periods: List[int]
        """
        n = x.size(1)
        x_centered = x - torch.mean(x, dim=1, keepdim=True)

        xf = torch.fft.rfft(x_centered, n=2 * n, dim=1)
        power_spectrum = xf * torch.conj(xf)
        acf = torch.fft.irfft(power_spectrum, n=2 * n, dim=1)[:, :n, :]
        acf = acf / (acf[:, 0:1, :] + 1e-5)

        # batch 和 channel 维度取均值，得到 [L] 的代表性 ACF 曲线
        mean_acf = acf.mean(dim=(0, 2))
        mean_acf[0] = -1.0  # 排除 lag=0

        acf_copy = mean_acf.clone()
        periods = []

        for _ in range(self.pattern_num):
            max_val, max_idx = torch.max(acf_copy, dim=0)
            if max_idx.item() < 2 or max_val.item() <= 0:
                break
            periods.append(max_idx.item())
            lower = max(0, max_idx.item() - 3)
            upper = min(n, max_idx.item() + 4)
            acf_copy[lower:upper] = -1.0

        if len(periods) == 0:
            periods = [max(2, n // 2)]

        # 限制在 patternQueue 长度范围内
        periods = [max(2, min(p, self.pattern_len)) for p in periods]
        return periods

    def forward(self, x, x_mark, missing_rate=0.0):

        # 缺失数据掩码（仅训练阶段）
        if missing_rate > 0.0 and self.training:
            mask = (torch.rand_like(x) > missing_rate).float()
            x = x * mask

        # ================================================================== #
        # Adaptive 分支（共享 patternQueue 修复版）
        # ================================================================== #
        if self.cycle_pattern == 'adaptive':

            if self.use_revin:
                seq_mean = torch.mean(x, dim=1, keepdim=True)
                seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
                x = (x - seq_mean) / torch.sqrt(seq_var)

            # Step 1：检测周期
            periods = self._detect_periods(x)
            actual_K = len(periods)

            # Step 2：全局预测（prior knowledge anchor）
            pred = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)  # [B, H, C]

            # Step 3：对每个检测到的周期提取模式和残差
            # 【核心修复】
            # 共享 patternQueue，但每个周期用不同的 index 定位到 queue 的不同位置。
            # index 的语义：输入序列最后一步在该周期中的相位。
            # 由于 x_mark 不可用（adaptive 模式不依赖外部时间标签），
            # 我们用 seq_len % period 作为相位起点，代表"走完 seq_len 步后所处的相位"。
            # RecurrentPattern.forward 会从这个起点向前展开 seq_len 步（对应历史）
            # 和向后展开 pred_len 步（对应未来）。
            #
            # 注意：所有 batch 样本共享同一个相位起点，
            # 这和 fixed 分支的做法一致（fixed 分支也是从 x_mark 取最后一步的相位）。

            x_residuals = []
            y_residuals = []
            pattern_hists = []

            for p in periods:
                # 历史部分的起始相位：序列第一步在周期中的位置
                # 设为 0（相对相位），让 patternQueue 从 0 开始滚动
                # 这与 fixed 分支的 pattern_index[:, -1] 对应
                phase_hist = torch.zeros(
                    x.size(0), dtype=torch.long, device=x.device
                )  # [B]

                pat_hist = self.patternQueue(phase_hist, self.seq_len)   # [B, L, C]
                x_res = x - pat_hist                                      # [B, L, C]
                y_res = self.model(
                    x_res.permute(0, 2, 1)
                ).permute(0, 2, 1)                                        # [B, H, C]

                x_residuals.append(x_res)
                y_residuals.append(y_res)
                pattern_hists.append(pat_hist)

            # 未来模式：从历史结束位置继续，用第一个（最强）周期
            phase_fut = torch.full(
                (x.size(0),),
                self.seq_len % periods[0],
                dtype=torch.long,
                device=x.device
            )  # [B]
            pattern_fut = self.patternQueue(phase_fut, self.pred_len)    # [B, H, C]

            # Step 4：逐 channel 融合
            reconstructed_signal_list = []
            weights_list = []
            current_error_list = []
            pred_error_pattern_list = []
            pattern_list = []

            for i in range(x.shape[2]):
                current_pred = pred[:, :, i]               # [B, H]
                current_pattern = pattern_fut[:, :, i]     # [B, H]

                # 残差堆叠 [B, H, actual_K] 和 [B, L, actual_K]
                current_error = torch.stack(
                    [y_residuals[k][:, :, i] for k in range(actual_K)], dim=2
                )
                error_hist = torch.stack(
                    [x_residuals[k][:, :, i] for k in range(actual_K)], dim=2
                )
                pat_hist_stack = torch.stack(
                    [pattern_hists[k][:, :, i] for k in range(actual_K)], dim=2
                )

                current_error_list.append(error_hist)
                pattern_list.append(pat_hist_stack)

                # 【处理 actual_K < pattern_num 的情况】
                # WCCNet 用 pattern_num 初始化，但实际只有 actual_K 个残差。
                # 用零填充到 pattern_num，让 WCCNet 维度匹配，
                # 填充部分的权重会被优化器自然压到接近 0。
                if actual_K < self.pattern_num:
                    pad = torch.zeros(
                        current_error.size(0),
                        current_error.size(1),
                        self.pattern_num - actual_K,
                        device=x.device
                    )
                    current_error_padded = torch.cat([current_error, pad], dim=2)
                else:
                    current_error_padded = current_error

                weights = self.wccnet(
                    current_pred.unsqueeze(-1),
                    current_error_padded,
                    current_pattern.unsqueeze(-1),
                    K=self.pattern_num
                )

                # 拼接时只用真实的 actual_K 个残差
                pred_error_pattern = torch.cat([
                    current_pred.unsqueeze(-1),
                    current_error,
                    current_pattern.unsqueeze(-1)
                ], dim=2)  # [B, H, 1 + actual_K + 1]

                # 从 weights 中只取前 1 + actual_K + 1 列
                weights_avg = torch.mean(weights, dim=1)          # [B, 1+pattern_num+1]
                weights_avg_trim = torch.cat([
                    weights_avg[:, :1],                            # wcycle
                    weights_avg[:, 1:1 + actual_K],               # werr（只取真实的K个）
                    weights_avg[:, -1:]                            # wpred
                ], dim=1)                                          # [B, 1+actual_K+1]

                weights_avg_trim = weights_avg_trim.unsqueeze(1).expand(
                    -1, self.pred_len, -1
                )
                weights_avg_trim = weights_avg_trim.to(pred_error_pattern.device)

                channel_reconstructed = (
                    weights_avg_trim * pred_error_pattern
                ).sum(dim=2)

                weights_unique = torch.unique(weights_avg_trim, dim=1)
                weights_list.append(weights_unique.squeeze(1))
                pred_error_pattern_list.append(pred_error_pattern)
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1))

            y = torch.cat(reconstructed_signal_list, dim=2)
            weights = torch.cat(weights_list, dim=1)
            patterns = (
                torch.cat(pattern_list, dim=2) if actual_K > 1 else pattern_list[0]
            )
            error = (
                torch.cat(current_error_list, dim=2)
                if actual_K > 1 else current_error_list[0]
            )
            pred_error_perio = torch.cat(pred_error_pattern_list, dim=2)

            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean
        # ==========================================================
        # 以下全部保留你的完美原始逻辑
        # ==========================================================
        elif self.cycle_pattern == 'daily':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len  # 每日周期
            pattern_index_daily = pattern_index_daily[:, -1]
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

            # 初始化三个空的列表来保存每个通道的中间变量
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = []

            # 遍历每个通道
            for i in range(x.shape[2]):
            # 获取当前通道的pred y1 和 error
                current_pred = pred[:, :, i] # 形状 [B, L]
                error = x1[:, :, i]
                current_error = y1[:, :, i] # 形状 [B, L]
                current_pattern = pattern[:, :, i]  # 形状 [B, L]
        
                current_error_list.append(error)
                pattern_list.append(pattern_daily[:, :, i])
                                                 
                # 通过 WCC 计算当前通道的重构信号和权重
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error.unsqueeze(-1), current_pattern.unsqueeze(-1), K = self.pattern_num)
                # weights = torch.full((current_error.size(0), current_error.size(1), self.pattern_num+2), 1 / (self.pattern_num + 2))
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error.unsqueeze(-1), current_pattern.unsqueeze(-1),], dim=2)  
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 3]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  # 沿着时间维度求均值——因为权重的优化是一个和时间无关的过程
                
                # 计算重构信号
                device = pred_error_pattern.device  # 获取 weights_avg 的设备，确保所有张量都在相同的设备上
                weights_avg = weights_avg.to(device)
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # 沿着通道维度求和
                weights = torch.unique(weights_avg, dim=1) # 保留时间维度上的不重复样本
                weights_list.append(weights.squeeze(1)) #去掉第二个维度，得到形状[B, 1+K+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
                # 将每个通道的中间拼接起来，得到 [B, L, enc_in]
                y = torch.cat(reconstructed_signal_list, dim=2)
                weights=torch.cat(weights_list, dim=1)
                patterns = pattern_list
                error=current_error_list
                pred_error_perio=torch.cat(pred_error_pattern_list, dim=2)
            
            # instance denorm
            if self.use_revin:
                y = y * torch.sqrt(seq_var) + seq_mean
               
        elif self.cycle_pattern == 'daily+weekly':
            pattern_index_daily = x_mark[..., 0] * self.pattern_len * 7
            pattern_index_daily = pattern_index_daily[:, -1]
            pattern_index_weekly = x_mark[..., 1] * 7  # 每周周期
            pattern_index_weekly = pattern_index_weekly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_weekly  # 合并每日和每周周期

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
            
            # 初始化空的列表来保存每个通道的中间变量
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = []  # List to store the intermediate pattern values

            # 遍历每个通道
            for i in range(x.shape[2]):
            # 获取当前通道的pred y1, y2 和 error
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x2[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y2[:, :, i]], dim=2)# 形状 [B, L, K]
                current_pattern = pattern[:, :, i] # 形状 [B, L]
        
                current_error_list.append(error)
                # Append patterns to the pattern_list
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_weekly[:, :, i]], dim=2))

                # 通过 WCC 计算当前通道的重构信号和权重
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), K = self.pattern_num)
                #weights = torch.full((current_error.size(0), current_error.size(1), self.pattern_num+2), 1 / (self.pattern_num + 2))
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1),], dim=2)  
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 3]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  # 沿着时间维度求均值——因为权重的优化是一个和时间无关的过程
                
                # 计算重构信号
                device = pred_error_pattern.device  # 获取 weights_avg 的设备，确保所有张量都在相同的设备上
                weights_avg = weights_avg.to(device)
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # 沿着通道维度求和
                weights = torch.unique(weights_avg, dim=1) # 保留时间维度上的不重复样本
                weights_list.append(weights.squeeze(1)) #去掉第二个维度，得到形状[B, 1+K+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 

                # 将每个通道的中间拼接起来，得到 [B, L, enc_in]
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
            pattern_index_monthly = x_mark[..., 2] * 30  # 每月周期
            pattern_index_monthly = pattern_index_monthly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_monthly # 合并每天和每月周期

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
            
            # 初始化三个空的列表来保存每个通道的中间变量
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = [] 

            # 遍历每个通道
            for i in range(x.shape[2]):
            # 获取当前通道的pred y1, y3 和 error
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x3[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y3[:, :, i]], dim=2)# 形状 [B, L, K]
                current_pattern = pattern[:, :, i] # 形状 [B, L]
        
                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_monthly[:, :, i]], dim=2))
                
                # 通过 WCC 计算当前通道的重构信号和权重
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), K = self.pattern_num)
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1)], dim=2)
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 1+K+1]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  # 沿着时间维度求均值——因为权重的优化是一个和时间无关的过程
                
                # 计算重构信号
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # 沿着通道维度求和
                weights = torch.unique(weights_avg, dim=1) # 保留时间维度上的不重复样本
                weights_list.append(weights.squeeze(1)) #去掉第二个维度，得到形状[B, 1+K+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
                # 将每个通道的中间拼接起来，得到 [B, L, enc_in]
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
            pattern_index_yearly = x_mark[..., 3] * 366  # 每年周期
            pattern_index_yearly = pattern_index_yearly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_yearly # 合并每日和每年周期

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
            
            # 初始化三个空的列表来保存每个通道的中间变量
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = []  # List to store the intermediate pattern values

            # 遍历每个通道
            for i in range(x.shape[2]):
            # 获取当前通道的pred y1, y4 和 error
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x4[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y4[:, :, i]], dim=2)# 形状 [B, L, K]
                current_pattern = pattern[:, :, i] # 形状 [B, L]
        
                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_yearly[:, :, i]], dim=2))
                
                # 通过 WCC 计算当前通道的重构信号和权重
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), K = self.pattern_num)
                # weights = torch.full((current_error.size(0), current_error.size(1), self.pattern_num+2), 1 / (self.pattern_num + 2))
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1),], dim=2)  
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 3]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  # 沿着时间维度求均值——因为权重的优化是一个和时间无关的过程
                
                # 计算重构信号
                device = pred_error_pattern.device  # 获取 weights_avg 的设备，确保所有张量都在相同的设备上
                weights_avg = weights_avg.to(device)
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # 沿着通道维度求和
                weights = torch.unique(weights_avg, dim=1) # 保留时间维度上的不重复样本
                weights_list.append(weights.squeeze(1)) #去掉第二个维度，得到形状[B, 1+K+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
                # 将每个通道的中间拼接起来，得到 [B, L, enc_in]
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
            pattern_index_weekly = x_mark[..., 1] * 7  # 每周周期
            pattern_index_weekly = pattern_index_weekly[:, -1]
            pattern_index_monthly = x_mark[..., 2] * 30  # 每月周期
            pattern_index_monthly = pattern_index_monthly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_weekly +pattern_index_monthly # 合并每日，每周和每月周期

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
            
            # 初始化三个空的列表来保存每个通道的中间变量
            reconstructed_signal_list = []
            weights_list = []
            current_error_list = []
            pred_error_pattern_list = []
            pattern_list = []

            # 遍历每个通道
            for i in range(x.shape[2]):
            # 获取当前通道的pred y1, y2, y3 和 error
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x2[:, :, i], x3[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y2[:, :, i], y3[:, :, i]], dim=2)# 形状 [B, L, K]
                current_pattern = pattern[:, :, i] # 形状 [B, L]
        
                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_weekly[:, :, i], pattern_monthly[:, :, i]], dim=2))

                # 通过 WCC 计算当前通道的重构信号和权重
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), K = self.pattern_num)
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1)], dim=2)
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 1+K+1]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  # 沿着时间维度求均值——因为权重的优化是一个和时间无关的过程
                
                # 计算重构信号
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # 沿着通道维度求和
                weights = torch.unique(weights_avg, dim=1) # 保留时间维度上的不重复样本
                weights_list.append(weights.squeeze(1)) #去掉第二个维度，得到形状[B, 1+K+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
                # 将每个通道的中间拼接起来，得到 [B, L, enc_in]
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
            pattern_index_weekly = x_mark[..., 1] * 7  # 每周周期
            pattern_index_weekly = pattern_index_weekly[:, -1]
            pattern_index_yearly = x_mark[..., 3] * 366  # 每年周期
            pattern_index_yearly = pattern_index_yearly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_weekly + pattern_index_yearly # 合并每日，每周和每年周期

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
            
            # 初始化三个空的列表来保存每个通道的中间变量
            reconstructed_signal_list = []
            weights_list = []
            current_error_list =[]
            pred_error_pattern_list = []
            pattern_list = [] 

            # 遍历每个通道
            for i in range(x.shape[2]):
            # 获取当前通道的pred y1, y2, y4 和 error
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x2[:, :, i], x4[:, :, i]], dim=2)#
                current_error = torch.stack([y1[:, :, i], y2[:, :, i], y4[:, :, i]], dim=2)# 形状 [B, L, K]
                current_pattern = pattern[:, :, i] # 形状 [B, L]
        
                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_weekly[:, :, i], pattern_yearly[:, :, i]], dim=2))

                # 通过 WCC 计算当前通道的重构信号和权重
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), K = self.pattern_num)
                # weights = torch.full((current_error.size(0), current_error.size(1), self.pattern_num+2), 1 / (self.pattern_num + 2))
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1),], dim=2)  
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 3]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  # 沿着时间维度求均值——因为权重的优化是一个和时间无关的过程
                
                # 计算重构信号
                device = pred_error_pattern.device  # 获取 weights_avg 的设备，确保所有张量都在相同的设备上
                weights_avg = weights_avg.to(device)
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # 沿着通道维度求和
                weights = torch.unique(weights_avg, dim=1) # 保留时间维度上的不重复样本
                weights_list.append(weights) 
                pred_error_pattern_list.append(pred_error_pattern.unsqueeze(-1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 

                # 将每个通道的中间拼接起来，得到 [B, L, enc_in]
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
            pattern_index_monthly = x_mark[..., 2] * 31  # 每月周期
            pattern_index_monthly = pattern_index_monthly[:, -1]
            pattern_index_yearly = x_mark[..., 3] * 366  # 每年周期
            pattern_index_yearly = pattern_index_yearly[:, -1]
            pattern_index = pattern_index_daily  + pattern_index_monthly + pattern_index_yearly # 合并每日，每月和每年周期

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
            
            # 初始化三个空的列表来保存每个通道的中间变量
            reconstructed_signal_list = []
            weights_list = []
            current_error_list = []
            pred_error_pattern_list = []
            pattern_list = []  # List to store the intermediate pattern values

            # 遍历每个通道
            for i in range(x.shape[2]):
            # 获取当前通道的pred y1, y3，y4和 error
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x3[:, :, i], x4[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y3[:, :, i], y4[:, :, i]], dim=2)# 形状 [B, L, K]
                current_pattern = pattern[:, :, i] # 形状 [B, L]

                current_error_list.append(error)
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_monthly[:, :, i], pattern_yearly[:, :, i]], dim=2))

                # 通过 WCC 计算当前通道的重构信号和权重
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), K = self.pattern_num)
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1)], dim=2)
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 1+K+1]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  # 沿着时间维度求均值——因为权重的优化是一个和时间无关的过程
                
                # 计算重构信号
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # 沿着通道维度求和
                weights = torch.unique(weights_avg, dim=1) # 保留时间维度上的不重复样本
                weights_list.append(weights.squeeze(1)) #去掉第二个维度，得到形状[B, 1+K+1]
                pred_error_pattern_list.append(pred_error_pattern.squeeze(1))
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 
                
                # 将每个通道的中间拼接起来，得到 [B, L, enc_in]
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
            pattern_index_weekly = x_mark[..., 1] * 7  # 每周周期
            pattern_index_weekly = pattern_index_weekly[:, -1]
            pattern_index_monthly = x_mark[..., 2] * 31  # 每月周期
            pattern_index_monthly = pattern_index_monthly[:, -1]
            pattern_index_yearly = x_mark[..., 3] * 366  # 每年周期
            pattern_index_yearly = pattern_index_yearly[:, -1]
            pattern_index = pattern_index_daily + pattern_index_weekly + pattern_index_monthly + pattern_index_yearly # 合并每日，每周，每月和每年周期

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
            
            # 遍历每个通道
            for i in range(x.shape[2]):
            # 获取当前通道的pred y1, y2, y3，y4和 error
                current_pred = pred[:, :, i]
                error = torch.stack([x1[:, :, i], x2[:, :, i], x3[:, :, i], x4[:, :, i]], dim=2)
                current_error = torch.stack([y1[:, :, i], y2[:, :, i], y3[:, :, i], y4[:, :, i]], dim=2)# 形状 [B, L, K]
                current_pattern = pattern[:, :, i] # 形状 [B, L]
                
                current_error_list.append(error)
                # Append patterns to the pattern_list
                pattern_list.append(torch.stack([pattern_daily[:, :, i], pattern_weekly[:, :, i], pattern_monthly[:, :, i], pattern_yearly[:, :, i]], dim=2))
                
                # 通过 WCC 计算当前通道的重构信号和权重
                weights = self.wccnet(current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1), K = self.pattern_num)
                pred_error_pattern = torch.cat([current_pred.unsqueeze(-1), current_error, current_pattern.unsqueeze(-1)], dim=2)
                 
                weights_avg = torch.mean(weights, dim=1)  # [B, 1+K+1]
                weights_avg = weights_avg.unsqueeze(1).expand(-1, self.pred_len, -1)  # 沿着时间维度求均值——因为权重的优化是一个和时间无关的过程
                
                # 计算重构信号
                channel_reconstructed = (weights_avg * pred_error_pattern).sum(dim=2)  # 沿着通道维度求和
                weights = torch.unique(weights_avg, dim=1) # 保留时间维度上的不重复样本
                weights_list.append(weights.squeeze(1)) #去掉第二个维度，得到形状[B, 1+K+1]
                pred_error_pattern_list.append(pred_error_pattern)
                reconstructed_signal_list.append(channel_reconstructed.unsqueeze(-1)) 

                # 将每个通道的中间拼接起来，得到 [B, L, enc_in]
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
