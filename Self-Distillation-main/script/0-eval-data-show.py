import argparse
import csv
import json
import os
import re
from datetime import datetime
from collections import defaultdict


ASSISTANT_ROLES = {"assistant", "gpt", "model"}
GOLDEN_TOKEN = "golden"


def is_eval_file(filename: str) -> bool:
    if not (filename.endswith(".json") or filename.endswith(".jsonl")):
        return False
    if filename.startswith("analysis_summary"):
        return False
    return True


def list_json_files(input_path: str) -> list[str]:
    if os.path.isfile(input_path):
        return [input_path] if is_eval_file(os.path.basename(input_path)) else []
    files = []
    for root, _, filenames in os.walk(input_path):
        for name in filenames:
            if is_eval_file(name):
                files.append(os.path.join(root, name))
    return sorted(files)


def iter_json_records(path: str):
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
    else:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                yield item
        elif isinstance(data, dict):
            if "data" in data and isinstance(data["data"], list):
                for item in data["data"]:
                    yield item
            elif "records" in data and isinstance(data["records"], list):
                for item in data["records"]:
                    yield item
            else:
                yield data


def extract_conversations(record: dict) -> list:
    conversations = record.get("conversations")
    if conversations is None:
        conversations = record.get("conversation")
    if not isinstance(conversations, list):
        return []
    return conversations


def count_rounds(conversations: list) -> int:
    count = 0
    for msg in conversations:
        if not isinstance(msg, dict):
            continue
        role = msg.get("from") or msg.get("role")
        if isinstance(role, str) and role.lower() in ASSISTANT_ROLES:
            count += 1
    return count


def count_golden(conversations: list) -> int:
    total = 0
    for msg in conversations:
        if not isinstance(msg, dict):
            continue
        role = msg.get("from") or msg.get("role")
        if not isinstance(role, str) or role.lower() not in ASSISTANT_ROLES:
            continue
        value = msg.get("value") if "value" in msg else msg.get("content")
        if not isinstance(value, str):
            continue
        total += value.lower().count(GOLDEN_TOKEN)
    return total


def calc_avg_response_length(conversations: list) -> float:
    """计算助手响应的平均长度"""
    total_length = 0
    count = 0
    for msg in conversations:
        if not isinstance(msg, dict):
            continue
        role = msg.get("from") or msg.get("role")
        if not isinstance(role, str) or role.lower() not in ASSISTANT_ROLES:
            continue
        value = msg.get("value") if "value" in msg else msg.get("content")
        if not isinstance(value, str):
            continue
        total_length += len(value)
        count += 1
    return total_length / count if count > 0 else 0.0


def extract_dataset_name(filename: str) -> str:
    """从文件名中提取数据集名称"""
    # 匹配模式: modelname_datasetname_result.jsonl
    match = re.search(r'_([^_]+)_result\.(jsonl|json)$', filename)
    if match:
        return match.group(1)
    return "unknown"


def extract_model_name(dirname: str) -> str:
    """从目录名中提取模型名称"""
    return os.path.basename(dirname)


def analyze_file(file_path: str) -> dict:
    num_records = 0
    sum_rounds = 0
    sum_messages = 0
    reward_sum = 0.0
    reward_count = 0
    success_sum = 0
    success_count = 0
    golden_total = 0
    response_length_sum = 0.0

    for record in iter_json_records(file_path):
        if not isinstance(record, dict):
            continue
        conversations = extract_conversations(record)
        num_messages = len(conversations)
        num_rounds = count_rounds(conversations)

        num_records += 1
        sum_rounds += num_rounds
        sum_messages += num_messages
        golden_total += count_golden(conversations)
        response_length_sum += calc_avg_response_length(conversations)

        reward = record.get("reward")
        if isinstance(reward, (int, float)):
            reward_sum += reward
            reward_count += 1

        success = record.get("success")
        if isinstance(success, (int, float, bool)):
            success_sum += int(success)
            success_count += 1

    avg_rounds = sum_rounds / num_records if num_records else 0.0
    avg_messages = sum_messages / num_records if num_records else 0.0
    avg_reward = reward_sum / reward_count if reward_count else None
    accuracy = success_sum / success_count if success_count else None
    avg_response_length = response_length_sum / num_records if num_records else 0.0
    golden_frequency = golden_total / num_records if num_records else 0.0

    return {
        "file": os.path.basename(file_path),
        "path": file_path,
        "dataset": extract_dataset_name(os.path.basename(file_path)),
        "num_records": num_records,
        "avg_rounds": avg_rounds,
        "avg_messages": avg_messages,
        "avg_reward": avg_reward,
        "accuracy": accuracy,
        "golden_count": golden_total,
        "golden_exists": golden_total > 0,
        "golden_frequency": golden_frequency,
        "avg_response_length": avg_response_length,
    }


def build_lines(summary: dict) -> list[str]:
    lines = []
    lines.append(f"输入路径: {summary['input_path']}")
    lines.append(f"文件数量: {summary['num_files']}")
    lines.append("")
    lines.append("各评测集统计:")
    for item in summary["files"]:
        accuracy = item["accuracy"]
        avg_reward = item["avg_reward"]
        accuracy_text = f"{accuracy:.4f}" if accuracy is not None else "N/A"
        avg_reward_text = f"{avg_reward:.4f}" if avg_reward is not None else "N/A"
        golden_text = "是" if item["golden_exists"] else "否"
        lines.append(
            f"- {item['file']} | 准确度: {accuracy_text} | 平均响应: {avg_reward_text} | 平均轮次: {item['avg_rounds']:.2f} | golden存在: {golden_text} | golden数量: {item['golden_count']}"
        )
    return lines


def format_value(value, precision=2, suffix=""):
    """格式化数值，处理None值"""
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{precision}f}{suffix}"
    return f"{value}{suffix}"


def get_accuracy_badge(accuracy: float | None) -> str:
    """根据准确率返回表情符号标识"""
    if accuracy is None:
        return ""
    if accuracy >= 0.7:
        return "🟢 "  # 优秀
    elif accuracy >= 0.4:
        return "🟡 "  # 良好
    elif accuracy >= 0.2:
        return "🟠 "  # 一般
    else:
        return "🔴 "  # 较差


def generate_csv_report(all_models_data: dict, output_dir: str, sort_by: str = "accuracy"):
    """
    生成CSV格式的评测报告

    Args:
        all_models_data: 字典，键为模型名，值为该模型的评测数据列表
        output_dir: 输出目录
        sort_by: 排序依据
    """
    os.makedirs(output_dir, exist_ok=True)

    # 收集所有数据集
    all_datasets = set()
    for model_data in all_models_data.values():
        for item in model_data:
            all_datasets.add(item["dataset"])
    all_datasets = sorted(list(all_datasets))

    # 计算每个模型的综合得分
    model_scores = []
    for model_name, model_data in all_models_data.items():
        total_accuracy = 0
        total_reward = 0
        total_rounds = 0
        total_golden_freq = 0
        total_response_length = 0
        valid_count = 0

        for item in model_data:
            if item["accuracy"] is not None:
                total_accuracy += item["accuracy"]
                valid_count += 1
            if item["avg_reward"] is not None:
                total_reward += item["avg_reward"]
            total_rounds += item["avg_rounds"]
            total_golden_freq += item["golden_frequency"]
            total_response_length += item["avg_response_length"]

        count = len(model_data) if model_data else 1
        model_scores.append({
            "model": model_name,
            "avg_accuracy": total_accuracy / valid_count if valid_count > 0 else 0,
            "avg_reward": total_reward / count,
            "avg_rounds": total_rounds / count,
            "avg_golden_freq": total_golden_freq / count,
            "avg_response_length": total_response_length / count,
            "dataset_count": count,
        })

    # 排序
    sort_key_map = {
        "accuracy": "avg_accuracy",
        "reward": "avg_reward",
        "rounds": "avg_rounds",
        "golden_freq": "avg_golden_freq",
        "response_length": "avg_response_length",
    }
    sort_key = sort_key_map.get(sort_by, "avg_accuracy")
    model_scores.sort(key=lambda x: x[sort_key], reverse=(sort_by != "rounds"))

    # 1. 生成综合排名表
    summary_file = os.path.join(output_dir, "01_model_ranking.csv")
    with open(summary_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["排名", "模型名称", "平均准确率", "平均Reward", "平均轮次", "Golden频率", "平均响应长度", "数据集数量"])
        for idx, score in enumerate(model_scores, 1):
            writer.writerow([
                idx,
                score["model"],
                round(score["avg_accuracy"], 4),
                round(score["avg_reward"], 4),
                round(score["avg_rounds"], 2),
                round(score["avg_golden_freq"], 2),
                round(score["avg_response_length"], 1),
                score["dataset_count"],
            ])

    # 2. 生成详细评测结果表
    detail_file = os.path.join(output_dir, "02_detailed_results.csv")
    with open(detail_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["模型名称", "数据集", "样本数", "准确率", "Reward", "平均轮次", "平均响应长度", "Golden频率", "Golden总数"])

        for score in model_scores:
            model_name = score["model"]
            model_data = all_models_data[model_name]
            for item in sorted(model_data, key=lambda x: x["dataset"]):
                writer.writerow([
                    model_name,
                    item["dataset"],
                    item["num_records"],
                    round(item["accuracy"], 4) if item["accuracy"] is not None else "N/A",
                    round(item["avg_reward"], 4) if item["avg_reward"] is not None else "N/A",
                    round(item["avg_rounds"], 2),
                    round(item["avg_response_length"], 1),
                    round(item["golden_frequency"], 2),
                    item["golden_count"],
                ])

    # 3. 按数据集生成对比表
    dataset_dir = os.path.join(output_dir, "03_dataset_comparison")
    os.makedirs(dataset_dir, exist_ok=True)

    for dataset in all_datasets:
        dataset_file = os.path.join(dataset_dir, f"{dataset}_comparison.csv")
        with open(dataset_file, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["排名", "模型名称", "样本数", "准确率", "Reward", "平均轮次", "平均响应长度", "Golden频率"])

            # 收集该数据集下所有模型的数据
            dataset_models = []
            for model_name, model_data in all_models_data.items():
                for item in model_data:
                    if item["dataset"] == dataset:
                        dataset_models.append({"model": model_name, **item})

            # 按准确率排序
            dataset_models.sort(key=lambda x: x["accuracy"] if x["accuracy"] is not None else -1, reverse=True)

            for idx, item in enumerate(dataset_models, 1):
                writer.writerow([
                    idx,
                    item["model"],
                    item["num_records"],
                    round(item["accuracy"], 4) if item["accuracy"] is not None else "N/A",
                    round(item["avg_reward"], 4) if item["avg_reward"] is not None else "N/A",
                    round(item["avg_rounds"], 2),
                    round(item["avg_response_length"], 1),
                    round(item["golden_frequency"], 2),
                ])

    # 4. 生成模型-数据集矩阵表
    matrix_file = os.path.join(output_dir, "04_accuracy_matrix.csv")
    with open(matrix_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = ["模型名称"] + all_datasets + ["平均准确率"]
        writer.writerow(header)

        for score in model_scores:
            model_name = score["model"]
            model_data = all_models_data[model_name]

            # 构建数据集到准确率的映射
            dataset_acc = {item["dataset"]: item["accuracy"] for item in model_data}

            row = [model_name]
            for dataset in all_datasets:
                acc = dataset_acc.get(dataset)
                row.append(round(acc, 4) if acc is not None else "N/A")
            row.append(round(score["avg_accuracy"], 4))
            writer.writerow(row)

    # 5. 生成统计摘要
    summary_text_file = os.path.join(output_dir, "00_summary.txt")
    with open(summary_text_file, "w", encoding="utf-8") as f:
        f.write(f"AgentGym 模型评测结果汇总\n")
        f.write(f"=" * 50 + "\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"评测模型总数: {len(all_models_data)}\n")
        f.write(f"数据集总数: {len(all_datasets)}\n")
        f.write(f"排序依据: {sort_by}\n\n")
        f.write(f"生成的CSV文件:\n")
        f.write(f"  1. 01_model_ranking.csv - 模型综合排名\n")
        f.write(f"  2. 02_detailed_results.csv - 详细评测结果\n")
        f.write(f"  3. 03_dataset_comparison/ - 各数据集对比表\n")
        f.write(f"  4. 04_accuracy_matrix.csv - 准确率矩阵\n")

    return output_dir


def generate_markdown_report(all_models_data: dict, output_path: str, sort_by: str = "accuracy"):
    """
    生成Markdown格式的评测报告

    Args:
        all_models_data: 字典，键为模型名，值为该模型的评测数据列表
        output_path: 输出文件路径
        sort_by: 排序依据 (accuracy, reward, rounds, golden_freq, response_length)
    """
    lines = []

    # 标题
    lines.append("# AgentGym 模型评测结果报告")
    lines.append("")
    lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # 收集所有数据集
    all_datasets = set()
    for model_data in all_models_data.values():
        for item in model_data:
            all_datasets.add(item["dataset"])
    all_datasets = sorted(list(all_datasets))

    # 计算每个模型的综合得分
    model_scores = []
    for model_name, model_data in all_models_data.items():
        total_accuracy = 0
        total_reward = 0
        total_rounds = 0
        total_golden_freq = 0
        total_response_length = 0
        valid_count = 0

        for item in model_data:
            if item["accuracy"] is not None:
                total_accuracy += item["accuracy"]
                valid_count += 1
            if item["avg_reward"] is not None:
                total_reward += item["avg_reward"]
            total_rounds += item["avg_rounds"]
            total_golden_freq += item["golden_frequency"]
            total_response_length += item["avg_response_length"]

        count = len(model_data) if model_data else 1
        model_scores.append({
            "model": model_name,
            "avg_accuracy": total_accuracy / valid_count if valid_count > 0 else 0,
            "avg_reward": total_reward / count,
            "avg_rounds": total_rounds / count,
            "avg_golden_freq": total_golden_freq / count,
            "avg_response_length": total_response_length / count,
            "dataset_count": count,
        })

    # 排序
    sort_key_map = {
        "accuracy": "avg_accuracy",
        "reward": "avg_reward",
        "rounds": "avg_rounds",
        "golden_freq": "avg_golden_freq",
        "response_length": "avg_response_length",
    }
    sort_key = sort_key_map.get(sort_by, "avg_accuracy")
    model_scores.sort(key=lambda x: x[sort_key], reverse=(sort_by != "rounds"))

    # 1. 模型综合排名表
    lines.append("## 1. 模型综合排名")
    lines.append("")
    lines.append("| 排名 | 模型名称 | 平均准确率 | 平均Reward | 平均轮次 | Golden频率 | 平均响应长度 | 数据集数量 |")
    lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|")

    for idx, score in enumerate(model_scores, 1):
        medal = ""
        if idx == 1:
            medal = "🥇 "
        elif idx == 2:
            medal = "🥈 "
        elif idx == 3:
            medal = "🥉 "

        lines.append(
            f"| {idx} | {medal}{score['model']} | "
            f"{format_value(score['avg_accuracy'], 4)} | "
            f"{format_value(score['avg_reward'], 4)} | "
            f"{format_value(score['avg_rounds'], 2)} | "
            f"{format_value(score['avg_golden_freq'], 2)} | "
            f"{format_value(score['avg_response_length'], 1)} | "
            f"{score['dataset_count']} |"
        )
    lines.append("")

    # 2. 各模型详细评测结果
    lines.append("## 2. 各模型详细评测结果")
    lines.append("")

    # 按排序后的顺序显示模型
    for score in model_scores:
        model_name = score["model"]
        model_data = all_models_data[model_name]

        # 按数据集排序
        model_data_sorted = sorted(model_data, key=lambda x: x["dataset"])

        lines.append(f"### {model_name}")
        lines.append("")
        lines.append("| 数据集 | 样本数 | 准确率 | Reward | 平均轮次 | 平均响应长度 | Golden频率 | Golden总数 |")
        lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

        for item in model_data_sorted:
            lines.append(
                f"| {item['dataset']} | "
                f"{item['num_records']} | "
                f"{format_value(item['accuracy'], 4)} | "
                f"{format_value(item['avg_reward'], 4)} | "
                f"{format_value(item['avg_rounds'], 2)} | "
                f"{format_value(item['avg_response_length'], 1)} | "
                f"{format_value(item['golden_frequency'], 2)} | "
                f"{item['golden_count']} |"
            )
        lines.append("")

    # 3. 按数据集视角的对比表
    lines.append("## 3. 数据集横向对比")
    lines.append("")

    for dataset in all_datasets:
        lines.append(f"### {dataset}")
        lines.append("")

        # 收集该数据集下所有模型的数据
        dataset_models = []
        for model_name, model_data in all_models_data.items():
            for item in model_data:
                if item["dataset"] == dataset:
                    dataset_models.append({
                        "model": model_name,
                        **item
                    })

        # 按准确率排序
        dataset_models.sort(key=lambda x: x["accuracy"] if x["accuracy"] is not None else -1, reverse=True)

        lines.append("| 排名 | 模型名称 | 样本数 | 准确率 | Reward | 平均轮次 | 平均响应长度 | Golden频率 |")
        lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|")

        for idx, item in enumerate(dataset_models, 1):
            medal = ""
            if idx == 1:
                medal = "🥇 "
            elif idx == 2:
                medal = "🥈 "
            elif idx == 3:
                medal = "🥉 "

            lines.append(
                f"| {idx} | {medal}{item['model']} | "
                f"{item['num_records']} | "
                f"{format_value(item['accuracy'], 4)} | "
                f"{format_value(item['avg_reward'], 4)} | "
                f"{format_value(item['avg_rounds'], 2)} | "
                f"{format_value(item['avg_response_length'], 1)} | "
                f"{format_value(item['golden_frequency'], 2)} |"
            )
        lines.append("")

    # 4. 汇总矩阵表
    lines.append("## 4. 模型-数据集准确率矩阵")
    lines.append("")

    # 构建矩阵
    matrix_header = "| 模型名称 | " + " | ".join(all_datasets) + " | 平均 |"
    matrix_sep = "|:---|" + "|".join([":---:"] * len(all_datasets)) + "|:---:"

    lines.append(matrix_header)
    lines.append(matrix_sep)

    for score in model_scores:
        model_name = score["model"]
        model_data = all_models_data[model_name]

        # 构建数据集到准确率的映射
        dataset_acc = {}
        for item in model_data:
            dataset_acc[item["dataset"]] = item["accuracy"]

        row_values = []
        for dataset in all_datasets:
            acc = dataset_acc.get(dataset)
            if acc is not None:
                badge = get_accuracy_badge(acc)
                row_values.append(f"{badge}{format_value(acc, 4)}")
            else:
                row_values.append("-")

        avg_badge = get_accuracy_badge(score['avg_accuracy'])
        lines.append(f"| {model_name} | " + " | ".join(row_values) + f" | {avg_badge}{format_value(score['avg_accuracy'], 4)} |")

    lines.append("")

    # 5. 统计摘要
    lines.append("## 5. 统计摘要")
    lines.append("")
    lines.append(f"- **评测模型总数**: {len(all_models_data)}")
    lines.append(f"- **数据集总数**: {len(all_datasets)}")
    lines.append(f"- **评测时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # 6. 指标说明
    lines.append("## 6. 指标说明")
    lines.append("")
    lines.append("| 指标 | 说明 |")
    lines.append("|:---|:---|")
    lines.append("| **准确率 (Accuracy)** | 任务成功次数 / 总任务数 |")
    lines.append("| **Reward** | 评测环境返回的平均奖励值 |")
    lines.append("| **平均轮次** | 完成任务所需的平均对话轮数 |")
    lines.append("| **平均响应长度** | 助手每次回复的平均字符数 |")
    lines.append("| **Golden频率** | 每轮对话中 'golden' 字符串出现的平均次数 |")
    lines.append("")

    # 写入文件
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return output_path


def write_summary(input_path: str, output_file: str | None = None) -> str:
    json_files = list_json_files(input_path)
    file_summaries = [analyze_file(path) for path in json_files]

    summary = {
        "input_path": input_path,
        "num_files": len(file_summaries),
        "files": file_summaries,
    }

    if output_file:
        target = output_file
    else:
        target = os.path.join(input_path, "analysis_summary.txt")

    lines = build_lines(summary)
    with open(target, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return target


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize AgentGym eval results into txt, markdown or csv report.")
    parser.add_argument("--input_path", type=str, required=True, help="Folder or file path.")
    parser.add_argument("--output_md", type=str, default=None, help="Output markdown report path.")
    parser.add_argument("--output_csv", type=str, default=None, help="Output csv report directory.")
    parser.add_argument("--sort_by", type=str, default="accuracy",
                        choices=["accuracy", "reward", "rounds", "golden_freq", "response_length"],
                        help="Sort models by this metric (default: accuracy)")
    return parser.parse_args()


def collect_all_models_data(result_dir: str) -> dict:
    """
    收集结果目录下所有模型的评测数据

    Returns:
        dict: 键为模型名，值为该模型的评测数据列表
    """
    all_models_data = {}

    if not os.path.isdir(result_dir):
        return all_models_data

    for model_name in sorted(os.listdir(result_dir)):
        model_path = os.path.join(result_dir, model_name)
        if not os.path.isdir(model_path):
            continue

        json_files = list_json_files(model_path)
        if json_files:
            model_data = [analyze_file(path) for path in json_files]
            all_models_data[model_name] = model_data

    return all_models_data


def main():
    args = parse_args()
    input_path = args.input_path

    # 如果指定了输出csv，则生成CSV报告
    if args.output_csv:
        all_models_data = collect_all_models_data(input_path)
        if all_models_data:
            output_csv = args.output_csv
            if not os.path.isabs(output_csv):
                output_csv = os.path.join(input_path, output_csv)
            output_path = generate_csv_report(all_models_data, output_csv, args.sort_by)
            print(f"Saved CSV reports to {output_path}/")
        else:
            print(f"No model data found in {input_path}")
        return

    # 如果指定了输出markdown，则生成综合报告
    if args.output_md:
        all_models_data = collect_all_models_data(input_path)
        if all_models_data:
            # 如果没有指定完整路径，默认保存到输入目录
            output_md = args.output_md
            if not os.path.isabs(output_md):
                output_md = os.path.join(input_path, output_md)
            output_path = generate_markdown_report(all_models_data, output_md, args.sort_by)
            print(f"Saved markdown report to {output_path}")
        else:
            print(f"No model data found in {input_path}")
        return

    # 原有的txt报告逻辑
    if os.path.isdir(input_path):
        subdirs = [
            os.path.join(input_path, name)
            for name in sorted(os.listdir(input_path))
            if os.path.isdir(os.path.join(input_path, name))
        ]
        if subdirs:
            for subdir in subdirs:
                output_path = write_summary(subdir)
                print(f"Saved summary to {output_path}")
            return

    output_path = write_summary(input_path, None)
    print(f"Saved summary to {output_path}")


if __name__ == "__main__":
    main()
