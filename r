#!/bin/bash
#SBATCH -J preprocess_shu                           # 作业名称
#SBATCH --mail-type=BEGIN,END,FAIL                  # 邮件通知开始和结束
#SBATCH -e /work/projects/project02629/%x.err.%j
#SBATCH -o /work/projects/project02629/%x.out.%j
#SBATCH -n 1                                        # 一个任务
#SBATCH --gres=gpu:a100:2                           # 使用 A100 GPU
#SBATCH --cpus-per-task=12                          # 每个任务用 12 个 CPU
#SBATCH --mem-per-cpu=2G                            # 每个 CPU 分配 2GB 内存
#SBATCH --account=project02629                      # 项目账户
#SBATCH -t 24:00:00                                 # 最长运行时间 24 小时

# clear the module
module purge

# activate the enviroment
CUR_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$CUR_DIR/.venv/bin/activate"

# run the command
$@

# deactivate the enviroment
deactivate