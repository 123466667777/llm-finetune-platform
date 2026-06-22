"""模型评估模块 —— 多维度自动评估微调后的模型

支持：
- 困惑度 (Perplexity)
- BLEU / ROUGE 文本质量
- 自定义测试集评估
- lm-eval-harness 标准基准
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from loguru import logger
import numpy as np
from tqdm import tqdm


def evaluate_perplexity(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    eval_file: str,
    max_samples: int = 100,
    max_length: int = 2048,
) -> float:
    """计算模型在评估集上的困惑度"""
    logger.info(f"计算困惑度: {eval_file} (max {max_samples} samples)")

    with open(eval_file, "r", encoding="utf-8") as f:
        texts = [json.loads(line) for line in f if line.strip()]

    if max_samples:
        texts = texts[:max_samples]

    total_loss = 0.0
    total_tokens = 0

    model.eval()
    with torch.no_grad():
        for item in tqdm(texts, desc="Perplexity"):
            # 获取文本
            if isinstance(item, dict):
                if "text" in item:
                    text = item["text"]
                elif "messages" in item:
                    text = tokenizer.apply_chat_template(
                        item["messages"], tokenize=False
                    )
                elif "output" in item:
                    text = item["output"]
                else:
                    text = json.dumps(item)
            else:
                text = str(item)

            # Tokenize
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(model.device)

            # 前向传播
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss

            total_loss += loss.item() * inputs["input_ids"].size(1)
            total_tokens += inputs["input_ids"].size(1)

    ppl = np.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")
    logger.info(f"困惑度: {ppl:.2f}")
    return ppl


def evaluate_generation_quality(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    test_data: list[dict],
    output_path: Optional[str] = None,
) -> dict:
    """评估生成质量（BLEU、ROUGE等）

    Args:
        model: 模型
        tokenizer: tokenizer
        test_data: 测试数据 [{"prompt": "...", "reference": "..."}]
        output_path: 结果保存路径

    Returns:
        评估指标字典
    """
    from sacrebleu import corpus_bleu
    from rouge_score import rouge_scorer

    logger.info(f"评估生成质量: {len(test_data)} 个测试样本")

    predictions = []
    references = []
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}

    model.eval()
    for item in tqdm(test_data, desc="Generating"):
        prompt = item["prompt"]
        reference = item["reference"]

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        predictions.append(generated)
        references.append(reference)

        # ROUGE
        scores = scorer.score(reference, generated)
        for key in rouge_scores:
            rouge_scores[key].append(scores[key].fmeasure)

    # 计算 BLEU
    bleu = corpus_bleu(predictions, [references])

    results = {
        "bleu": round(bleu.score, 2),
        "rouge1": round(np.mean(rouge_scores["rouge1"]) * 100, 2),
        "rouge2": round(np.mean(rouge_scores["rouge2"]) * 100, 2),
        "rougeL": round(np.mean(rouge_scores["rougeL"]) * 100, 2),
        "num_samples": len(test_data),
    }

    logger.info(f"评估结果: {json.dumps(results, indent=2)}")

    if output_path:
        output_file = Path(output_path) / "generation_metrics.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump({
                "metrics": results,
                "samples": [
                    {"prompt": p, "reference": r, "generated": g}
                    for p, r, g in zip(
                        [d["prompt"] for d in test_data],
                        references,
                        predictions,
                    )
                ],
            }, f, ensure_ascii=False, indent=2)

    return results


def run_evaluation(
    model_path: str,
    eval_data: Optional[str] = None,
    benchmark: Optional[str] = None,
    output_dir: str = "./output/eval_results",
    max_samples: int = 100,
) -> dict:
    """完整评估流程

    Args:
        model_path: 模型路径
        eval_data: 评估数据文件
        benchmark: 标准基准名称 (mmlu, hellaswag 等)
        output_dir: 结果输出目录
        max_samples: 最大评估样本数

    Returns:
        评估结果字典
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    logger.info(f"加载模型: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_results = {}

    # 困惑度评估
    if eval_data and Path(eval_data).exists():
        ppl = evaluate_perplexity(model, tokenizer, eval_data, max_samples)
        all_results["perplexity"] = ppl

    # 标准基准评估 (通过 lm-eval-harness)
    if benchmark:
        logger.info(f"运行基准测试: {benchmark}")
        try:
            import lm_eval
            from lm_eval.models.huggingface import HFLM

            lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8)
            results = lm_eval.simple_evaluate(
                model=lm_obj,
                tasks=benchmark.split(","),
                num_fewshot=5,
                limit=max_samples,
            )
            all_results["benchmark"] = results.get("results", {})
            logger.info(f"基准测试结果: {json.dumps(all_results['benchmark'], indent=2)}")
        except ImportError:
            logger.warning("lm-eval-harness 未安装，跳过基准测试")
        except Exception as e:
            logger.error(f"基准测试失败: {e}")

    # 保存结果
    with open(output_dir / "evaluation_results.json", "w") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)

    logger.info(f"评估结果已保存: {output_dir}")
    return all_results


# ── CLI ──
def main():
    parser = argparse.ArgumentParser(description="模型评估")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--eval_data", type=str, default=None, help="评估数据文件")
    parser.add_argument("--benchmark", type=str, default=None,
                        help="基准测试 (如 'mmlu,hellaswag')")
    parser.add_argument("--output_dir", type=str, default="./output/eval_results")
    parser.add_argument("--max_samples", type=int, default=100)

    args = parser.parse_args()
    run_evaluation(
        model_path=args.model_path,
        eval_data=args.eval_data,
        benchmark=args.benchmark,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
