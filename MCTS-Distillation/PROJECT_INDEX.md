# ExpDistillation 项目索引

## 目录结构

```
ExpDistillation/
├── README.md                       # 主文档：项目介绍、快速开始
├── PROJECT_SUMMARY.md              # 项目总结：架构与实现
├── SFT_MCTS_FRAMEWORK.md           # SFT-MCTS框架详细文档
├── mcts_visualizer.py              # MCTS可视化工具
├── run_mcts_llm.py                 # 主入口：运行MCTS搜索
├── run_*.sh                        # 运行脚本（DeepSeek/Qwen + SFT/Random PUCT）
│
├── mcts_llm/                       # 核心代码库
│   ├── core/                       # MCTS核心实现
│   │   ├── node.py                 # MCTS节点定义
│   │   ├── searcher.py             # MCTS搜索器
│   │   └── strategies.py           # 选择策略（UCT/PUCT等）
│   ├── models/                     # LLM模型接口
│   │   ├── base.py                 # 基类
│   │   ├── vllm_model.py           # vLLM实现
│   │   └── api_model.py            # API模型实现
│   └── env/                        # 环境封装
│       ├── base_env.py             # 基类
│       └── alfworld_env.py         # AlfWorld环境
│
├── test/                           # 测试脚本目录
│   ├── test_mcts_flow.py           # MCTS流程测试（Mock模型）
│   ├── run_simple_test.py          # 简单运行测试（DeepSeek API）
│   ├── test_compute_logprob.py     # logprob计算测试
│   ├── test_env_clone.py           # 环境克隆测试
│   ├── test_global_selection.py    # 全局选择策略测试
│   ├── test_sft_extraction.py      # SFT数据提取测试
│   ├── test_vllm_*.py              # vLLM相关测试（5个文件）
│   ├── test_trajectory_save.py     # 轨迹保存测试
│   ├── test_gold_trajectories.py   # 黄金轨迹测试
│   ├── diagnose_*.py               # 诊断工具（3个文件）
│   ├── analyze_*.py                # 分析工具（2个文件）
│   └── verify_*.py                 # 验证工具（1个文件）
│
└── docs/                           # 技术文档目录
    ├── MCTS_FRAMEWORK.md           # MCTS框架设计文档
    ├── SFT_MCTS_FRAMEWORK.md       # SFT-MCTS框架详细文档
    ├── MCTS_DEBUG_GUIDE.md         # MCTS调试指南
    ├── MCTS_EXPANSION_FIX.md       # 扩展问题修复总结
    ├── SELECTION_LOGIC_FIX.md      # 选择逻辑修复文档
    ├── SFT_EXTRACTION_FIX.md       # SFT提取修复文档
    ├── NODE_VALUE_ANALYSIS.md      # 节点价值分析
    ├── TRAJECTORY_SAVE_FEATURE.md  # 轨迹保存功能说明
    └── ...                         # 其他分析文档
```

---

## 核心文件说明

### 入口文件

| 文件 | 用途 | 参数示例 |
|------|------|----------|
| `run_mcts_llm.py` | 主入口 | `--model_type vllm --model_path /path --use_sft` |
| `run_qwen_alfworld_sft.sh` | SFT模式运行脚本 | 使用Qwen模型+SFT轨迹初始化 |
| `run_deepseek_alfworld.sh` | API模式运行脚本 | 使用DeepSeek API |
| `mcts_visualizer.py` | 可视化工具 | 访问 http://localhost:8509 |

### 核心模块 (mcts_llm/)

| 模块 | 文件 | 说明 |
|------|------|------|
| core/node.py | MCTSNode | 节点数据结构，包含visit_count, q_value, prior, is_golden_path, is_success等 |
| core/searcher.py | LLMMCTSSearcher | MCTS搜索器，实现Selection/Expansion/Evaluation/Backup |
| core/strategies.py | SelectionStrategy | UCT/PUCT/RandomPUCT/Greedy/EpsilonGreedy选择策略 |
| models/vllm_model.py | VLLMModel | vLLM本地推理实现，支持compute_logprob |
| models/api_model.py | APILLMModel | OpenAI API接口实现 |
| env/alfworld_env.py | AlfWorldEnvWrapper | AlfWorld环境封装 |

---

## 测试脚本索引 (test/)

### 功能测试

| 测试脚本 | 用途 | 依赖 |
|----------|------|------|
| `test_mcts_flow.py` | 使用Mock模型测试完整MCTS流程 | 无外部依赖 |
| `run_simple_test.py` | 使用DeepSeek API测试单任务 | 需要API key |
| `test_compute_logprob.py` | 测试logprob计算功能 | vLLM模型 |

### 组件测试

| 测试脚本 | 测试内容 |
|----------|----------|
| `test_env_clone.py` | 环境克隆和状态恢复 |
| `test_global_selection.py` | 全局选择策略（softmax概率选择） |
| `test_sft_extraction.py` | SFT数据格式解析和提取 |
| `test_trajectory_save.py` | 轨迹数据保存和加载 |
| `test_gold_trajectories.py` | 黄金轨迹采样和验证 |

### vLLM模型测试

| 测试脚本 | 说明 |
|----------|------|
| `test_vllm_simple.py` | 基础generate和logprob测试 |
| `test_vllm_logprob.py` | prompt_logprobs详细测试 |
| `test_vllm_detailed.py` | 复杂场景测试 |
| `test_vllm_verify.py` | 概率计算验证 |

### 诊断分析工具

| 脚本 | 用途 | 输入 |
|------|------|------|
| `diagnose_mcts.py` | 诊断MCTS结果文件 | `task_*_mcts.json` |
| `diagnose_expansion.py` | 分析扩展问题 | `task_*_mcts.json` |
| `analyze_expansion_issue.py` | 模拟黄金路径结构分析 | - |
| `analyze_sft_data.py` | 分析SFT数据集结构 | `alfworld_train.json` |
| `verify_sampled_trajectories.py` | 验证采样轨迹有效性 | `task_traj_*.json` |

### 修复验证测试

| 测试脚本 | 验证的修复 |
|----------|-----------|
| `test_sft_fix.py` | SFT轨迹提取修复 |
| `test_fix.py` / `test_fix_simple.py` | 环境克隆和扩展修复 |
| `test_env_isolation.py` | 环境重置隔离性测试 |

---

## 文档索引 (docs/)

### 框架设计文档

| 文档 | 内容 |
|------|------|
| `MCTS_FRAMEWORK.md` | MCTS框架总体设计、流程图、数据结构 |
| `SFT_MCTS_FRAMEWORK.md` | SFT-MCTS框架详细文档、使用流程 |

### 调试与修复文档

| 文档 | 问题/主题 |
|------|-----------|
| `MCTS_DEBUG_GUIDE.md` | 扩展问题诊断指南 |
| `MCTS_EXPANSION_FIX.md` | 扩展问题修复总结 |
| `MCTS_NO_EXPANSION_ANALYSIS.md` | 不扩展问题分析 |
| `MCTS_BRANCH_EXPANSION_FIX.md` | 分支扩展问题修复 |
| `SINGLE_EXPANSION_ISSUE.md` | 只扩展一次问题 |
| `SINGLE_EXPANSION_FIX_IMPLEMENTATION.md` | 单次扩展修复实施 |
| `ROOT_ONLY_EXPANSION_BUG.md` | 仅扩展根节点问题 |
| `SELECTION_LOGIC_FIX.md` | 选择逻辑修复 |

### SFT相关文档

| 文档 | 内容 |
|------|------|
| `SFT_EXTRACTION_FIX.md` | SFT轨迹提取修复 |
| `SFT_FIX_SUMMARY.md` | SFT构建修复总结 |
| `SFT_ISSUE_ANALYSIS.md` | SFT构建问题分析 |

### 功能说明文档

| 文档 | 内容 |
|------|------|
| `TRAJECTORY_SAVE_FEATURE.md` | 轨迹保存功能说明 |
| `TRAJECTORY_VERIFICATION.md` | 轨迹验证工具使用 |
| `NODE_VALUE_ANALYSIS.md` | 节点价值计算详解 |
| `ENV_CLONE_VERIFICATION_REPORT.md` | 环境克隆验证报告 |

### 总结文档

| 文档 | 内容 |
|------|------|
| `FINAL_FIX_SUMMARY.md` | SFT-MCTS框架完整修复总结 |

---

## 快速使用指南

### 1. 环境准备

```bash
# 启动AlfWorld服务器
cd /data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agentenv-alfworld
python server.py --port 36003
```

### 2. 运行测试

```bash
# 测试MCTS流程（Mock模型，无外部依赖）
python test/test_mcts_flow.py

# 测试SFT提取
python test/test_sft_extraction.py

# 测试vLLM logprob计算
python test/test_compute_logprob.py
```

### 3. 运行MCTS搜索

```bash
# 使用SFT轨迹初始化
bash run_qwen_alfworld_sft.sh

# 或使用DeepSeek API
bash run_deepseek_alfworld.sh
```

### 4. 可视化结果

```bash
python mcts_visualizer.py
# 访问 http://localhost:8509
```

### 5. 分析结果

```bash
# 诊断MCTS结果
python test/diagnose_mcts.py mcts_results/task_0000_mcts.json

# 验证采样轨迹
python test/verify_sampled_trajectories.py
```

---

## 关键问题速查

| 问题现象 | 相关文档 | 测试脚本 |
|----------|----------|----------|
| 只扩展一次 | `SINGLE_EXPANSION_ISSUE.md` | `test_global_selection.py` |
| 不扩展 | `MCTS_NO_EXPANSION_ANALYSIS.md` | `diagnose_expansion.py` |
| 仅扩展根节点 | `ROOT_ONLY_EXPANSION_BUG.md` | `test_mcts_flow.py` |
| SFT提取错误 | `SFT_EXTRACTION_FIX.md` | `test_sft_extraction.py` |
| 节点价值为0 | `NODE_VALUE_ANALYSIS.md` | `diagnose_mcts.py` |
| 环境状态错误 | `ENV_CLONE_VERIFICATION_REPORT.md` | `test_env_clone.py` |

---

## 开发维护

### 添加新测试

将测试脚本放入 `test/` 目录，命名规范：`test_<feature>.py`

### 添加新文档

将文档放入 `docs/` 目录，命名规范：`<TOPIC>_<TYPE>.md`

### 代码修改后

1. 运行 `test/test_mcts_flow.py` 验证基础功能
2. 运行相关功能测试（如修改SFT则运行 `test_sft_extraction.py`）
3. 如有修复，创建 `docs/<ISSUE>_FIX.md` 记录

---

## 文件组织历史

### 已整理的文件

| 原位置 | 新位置 | 说明 |
|--------|--------|------|
| `test_*.py` (根目录) | `test/` | 测试脚本已归集 |
| `verify_fix.md` | `docs/` | 验证报告已归集 |
| `verification_report.md` | `docs/` | 验证报告已归集 |

### 已删除/合并的文档

- `test/FIX_SUMMARY.md` → 内容已合并到 `docs/FINAL_FIX_SUMMARY.md`
