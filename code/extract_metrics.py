import os
import re
import pandas as pd

def extract_experiment_results(folder_path, output_file):
    all_results = []
    
    if not os.path.exists(folder_path):
        print(f"错误: 找不到文件夹 '{folder_path}'，请检查路径。")
        return

    # 兼容不同数据集、不同预测长度的正则
    filename_pattern = re.compile(r"result_([A-Za-z0-9]+)_(\d+)_Missing_([\d\.]+)_([A-Za-z0-9_\-]+)\.txt")
    
    # 提取 mse 和 mae 的正则
    metrics_pattern = re.compile(r"mse:([\d\.\-]+),\s+mae:([\d\.\-]+)")

    print("开始解析日志文件...")

    for filename in os.listdir(folder_path):
        if not filename.endswith('.txt'):
            continue
            
        file_match = filename_pattern.match(filename)
        if file_match:
            dataset = file_match.group(1)
            length = file_match.group(2)
            missing = file_match.group(3)
            model = file_match.group(4)
            
            file_path = os.path.join(folder_path, filename)
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    
                    # === 【核心修改点】 ===
                    # 使用 findall 获取文件中所有的匹配项，返回一个列表
                    matches = metrics_pattern.findall(content)
                    
                    if matches:
                        # 列表的 [-1] 索引代表取最后一个元素（即文件最下方、最新的结果）
                        last_match = matches[-1]
                        
                        # last_match 是一个元组，如 ('0.216900...', '0.308051...')
                        mse = float(last_match[0])
                        mae = float(last_match[1])
                        
                        all_results.append({
                            "Dataset": dataset,
                            "Model": model,
                            "Length": int(length),
                            "Missing": float(missing),
                            "MSE": mse,
                            "MAE": mae
                        })
                    else:
                        print(f"警告: 文件 {filename} 内未找到 mse/mae 数据。")
            except Exception as e:
                print(f"读取文件 {filename} 时出错: {e}")

    if all_results:
        df = pd.DataFrame(all_results)
        
        # 排序
        df = df.sort_values(by=["Dataset", "Model", "Length", "Missing"]).reset_index(drop=True)
        
        # 保存
        if output_file.endswith('.xlsx'):
            df.to_excel(output_file, index=False)
        else:
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            
        print("-" * 30)
        print(f"成功汇总 {len(df)} 组实验数据！(已自动提取各文件最新结果)")
        print(f"结果已保存至: {output_file}")
    else:
        print("未提取到任何有效数据。请检查文件名是否符合规范。")

if __name__ == "__main__":
    target_folder = "metric" 
    output_filename = "experiment_summary.csv" 

    extract_experiment_results(target_folder, output_filename)