import os
import json
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr
from typing import Dict, List, Any, Optional

# ==============================
# Benchmark config (hardcoded)
# ==============================

MAIN_BENCHMARKS = {
    "belebele_ukr_Cyrl": {"metric": "acc", "name": "Belebele Ukrainian"},
    "global_mmlu_full_uk": {"metric": "acc", "name": "MMLU Ukrainian"},
    "flores_uk": {"metric": "bleu", "name": "FLORES Ukrainian"},
    "long_flores_uk": {"metric": "bleu", "name": "Long FLORES Ukrainian"},
    "squad_uk": {"metric": "f1", "name": "SQuAD Ukrainian"},
    "xlsum_uk": {"metric": "bleu", "name": "XLSum Ukrainian"},
}

MMLU_BENCHMARKS = {
    "global_mmlu_full_uk_humanities": {"metric": "acc", "name": "MMLU - Humanities"},
    "global_mmlu_full_uk_stem": {"metric": "acc", "name": "MMLU - STEM"},
    "global_mmlu_full_uk_social_sciences": {
        "metric": "acc", "name": "MMLU - Social Sciences"
    },
    "global_mmlu_full_uk_other": {"metric": "acc", "name": "MMLU - Other"},
}

FLORES_BENCHMARKS = {
    "flores_uk-en": {"metric": "bleu", "name": "FLORES UK→EN"},
    "flores_en-uk": {"metric": "bleu", "name": "FLORES EN→UK"},
    "flores_uk-ru": {"metric": "bleu", "name": "FLORES UK→RU"},
    "flores_ru-uk": {"metric": "bleu", "name": "FLORES RU→UK"},
    "flores_uk-de": {"metric": "bleu", "name": "FLORES UK→DE"},
    "flores_de-uk": {"metric": "bleu", "name": "FLORES DE→UK"},
    "flores_uk-pl": {"metric": "bleu", "name": "FLORES UK→PL"},
    "flores_pl-uk": {"metric": "bleu", "name": "FLORES PL→UK"},
    "flores_uk-cs": {"metric": "bleu", "name": "FLORES UK→CS"},
    "flores_cs-uk": {"metric": "bleu", "name": "FLORES CS→UK"},
}

LONG_FLORES_BENCHMARKS = {
    "long_flores_uk-en": {"metric": "bleu", "name": "Long FLORES UK→EN"},
    "long_flores_en-uk": {"metric": "bleu", "name": "Long FLORES EN→UK"},
    "long_flores_uk-ru": {"metric": "bleu", "name": "Long FLORES UK→RU"},
    "long_flores_ru-uk": {"metric": "bleu", "name": "Long FLORES RU→UK"},
    "long_flores_uk-de": {"metric": "bleu", "name": "Long FLORES UK→DE"},
    "long_flores_de-uk": {"metric": "bleu", "name": "Long FLORES DE→UK"},
    "long_flores_uk-pl": {"metric": "bleu", "name": "Long FLORES UK→PL"},
    "long_flores_pl-uk": {"metric": "bleu", "name": "Long FLORES PL→UK"},
    "long_flores_uk-cs": {"metric": "bleu", "name": "Long FLORES UK→CS"},
    "long_flores_cs-uk": {"metric": "bleu", "name": "Long FLORES CS→UK"},
}

# ---- New: Leaderboard group + PIQA (hardcoded from YAML) ----
def _lb_task_variants(task_key: str, pretty_prefix: str) -> Dict[str, Dict[str, str]]:
    return {
        f"{task_key}_acc": {
            "source": task_key, "metric": "acc", "name": f"{pretty_prefix} (acc)"
        },
        f"{task_key}_acc_norm": {
            "source": task_key, "metric": "acc_norm", "name": f"{pretty_prefix} (acc_norm)"
        },
        f"{task_key}_exact_match": {
            "source": task_key, "metric": "exact_match", "name": f"{pretty_prefix} (exact_match)"
        },
        f"{task_key}_inst_loose": {
            "source": task_key, "metric": "inst_level_loose_acc", "name": f"{pretty_prefix} (inst loose acc)"
        },
        f"{task_key}_inst_strict": {
            "source": task_key, "metric": "inst_level_strict_acc", "name": f"{pretty_prefix} (inst strict acc)"
        },
        f"{task_key}_prompt_loose": {
            "source": task_key, "metric": "prompt_level_loose_acc", "name": f"{pretty_prefix} (prompt loose acc)"
        },
        f"{task_key}_prompt_strict": {
            "source": task_key, "metric": "prompt_level_strict_acc", "name": f"{pretty_prefix} (prompt strict acc)"
        },
    }

LEADERBOARD_GROUP_BENCHMARKS: Dict[str, Dict[str, str]] = {
    **_lb_task_variants("leaderboard_mmlu_pro", "MMLU-Pro"),
    **_lb_task_variants("leaderboard_bbh", "BBH"),
    **_lb_task_variants("leaderboard_gpqa", "GPQA"),
    **_lb_task_variants("leaderboard_math_hard", "MATH-Hard"),
    **_lb_task_variants("leaderboard_ifeval", "IFEval"),
    **_lb_task_variants("leaderboard_musr", "MuSR"),
}

PIQA_BENCHMARKS = {
    "piqa_acc": {"source": "piqa", "metric": "acc", "name": "PIQA (acc)"},
    "piqa_acc_norm": {"source": "piqa", "metric": "acc_norm", "name": "PIQA (acc_norm)"},
}

ALL_BENCHMARKS = {
    **MAIN_BENCHMARKS,
    **MMLU_BENCHMARKS,
    **FLORES_BENCHMARKS,
    **LONG_FLORES_BENCHMARKS,
    **LEADERBOARD_GROUP_BENCHMARKS,
    **PIQA_BENCHMARKS,
}

# For group aggregation when top-level keys are absent
AGGREGATE_PREFIX_OVERRIDE = {
    "leaderboard_bbh": "leaderboard_bbh_",
    "leaderboard_gpqa": "leaderboard_gpqa_",
    "leaderboard_math_hard": "leaderboard_math_",   # subtasks: leaderboard_math_*_hard
    "leaderboard_musr": "leaderboard_musr_",
    "leaderboard_mmlu_pro": "leaderboard_mmlu_pro_",
    # ifeval generally reports directly at "leaderboard_ifeval"
}

# ==============================
# Helpers
# ==============================

def extract_model_name(file_path: str) -> str:
    parts = file_path.split(os.sep)
    if len(parts) >= 2:
        return parts[-2]
    return os.path.basename(file_path).replace("results_", "").replace(".json", "")

def _metric_from_result(result_obj: Dict[str, Any], metric_name: str):
    if result_obj is None:
        return None
    if f"{metric_name},none" in result_obj:
        return result_obj.get(f"{metric_name},none")
    if metric_name in result_obj:
        return result_obj.get(metric_name)
    return None

def _aggregate_by_prefix(results_dict: Dict[str, Any], prefix: str, metric_name: str):
    vals = []
    for k, v in results_dict.items():
        if k.startswith(prefix):
            val = _metric_from_result(v, metric_name)
            if isinstance(val, (int, float)) or (isinstance(val, str) and val.replace('.','',1).isdigit()):
                try:
                    vals.append(float(val))
                except Exception:
                    pass
    if not vals:
        return None
    return float(np.mean(vals))

def load_results(results_dir: str = "eval-results") -> List[Dict[str, Any]]:
    all_results = []
    pattern = os.path.join(results_dir, "**", "results*.json")
    result_files = glob.glob(pattern, recursive=True)
    if not result_files:
        return [{"model_name": "No models found - Add files to eval-results directory"}]
    for file_path in result_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            parent_folder = os.path.basename(os.path.dirname(os.path.dirname(file_path)))
            model_name = data.get("model_name", extract_model_name(file_path))
            model_name = os.path.join(parent_folder, model_name)

            # Disambiguate duplicate model names
            if any(model_name == k.get("model_name") for k in all_results):
                base, suffix = model_name, 2
                while any(f"{base}#{suffix}" == k.get("model_name") for k in all_results):
                    suffix += 1
                model_name = f"{base}#{suffix}"

            model_results = {"model_name": model_name}
            res = data.get("results", {})

            for benchmark_key, cfg in ALL_BENCHMARKS.items():
                metric = cfg["metric"]
                source = cfg.get("source", benchmark_key)

                # 1) direct lookup
                value = None
                if source in res:
                    value = _metric_from_result(res.get(source), metric)

                # 2) if missing, try prefix aggregation
                if value is None:
                    prefix = AGGREGATE_PREFIX_OVERRIDE.get(source, source + "_")
                    value = _aggregate_by_prefix(res, prefix, metric)

                if value is not None:
                    model_results[benchmark_key] = value

            all_results.append(model_results)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    return all_results

def create_dataframe(results: List[Dict[str, Any]], benchmark_set: Dict[str, Dict], normalize_scores: bool = True) -> pd.DataFrame:
    if not results:
        cols = ["Model"] + [cfg["name"] for _, cfg in benchmark_set.items()]
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(results)
    if "model_name" not in df.columns:
        df["model_name"] = np.nan
    for benchmark in benchmark_set.keys():
        if benchmark not in df.columns:
            df[benchmark] = np.nan
    columns = ["model_name"] + list(benchmark_set.keys())
    column_mapping = {"model_name": "Model"}
    column_mapping.update({k: v["name"] for k, v in benchmark_set.items()})
    result_df = df[columns].rename(columns=column_mapping)
    if normalize_scores and len(result_df) > 0:
        for col in result_df.columns:
            if col != "Model":
                series = pd.to_numeric(result_df[col], errors="coerce")
                if (
                    "acc" in col.lower()
                    or col in ["Belebele Ukrainian", "MMLU Ukrainian", "SQuAD Ukrainian"]
                ) and series.mean(skipna=True) < 1:
                    result_df[col] = (series * 100).round(2)
                else:
                    result_df[col] = series.round(2)
    return result_df

def calculate_average_rank(df: pd.DataFrame, include_columns: Optional[List[str]] = None) -> pd.DataFrame:
    if len(df.columns) <= 1:
        return df
    if include_columns is None:
        metric_columns = [c for c in df.columns if c != "Model"]
    else:
        metric_columns = [c for c in include_columns if c in df.columns and c != "Model"]
        if not metric_columns:
            out = df.copy()
            out["Average Rank"] = np.nan
            return out
    metrics_numeric = df[metric_columns].apply(pd.to_numeric, errors="coerce")
    ranks = metrics_numeric.rank(ascending=False, method="min")
    avg_rank = ranks.mean(axis=1).round(2)
    out = df.copy()
    out["Average Rank"] = avg_rank
    return out

def create_relative_scores(df: pd.DataFrame) -> pd.DataFrame:
    if len(df.columns) <= 1:
        return df
    result_df = df.copy()
    metric_columns = [col for col in df.columns if col not in ["Model", "Average Rank"]]
    for col in metric_columns:
        max_val = pd.to_numeric(df[col], errors="coerce").max()
        if pd.notna(max_val) and max_val > 0:
            result_df[f"{col} (% of best)"] = (pd.to_numeric(df[col], errors="coerce") / max_val * 100).round(1)
            result_df = result_df.drop(columns=[col])
    return result_df

def create_bar_chart(df: pd.DataFrame, metric: str) -> Optional[plt.Figure]:
    if metric not in df.columns or len(df) == 0:
        return None
    sorted_df = df.sort_values(metric, ascending=False)
    plt.figure(figsize=(12, 6))
    sns.barplot(x="Model", y=metric, data=sorted_df)
    plt.title(f"Model Performance: {metric}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return plt.gcf()

def create_radar_chart(df: pd.DataFrame, models: List[str]) -> Optional[plt.Figure]:
    if len(models) == 0 or len(df) == 0:
        return None
    metrics = [c for c in df.columns if c not in ["Model", "Average Rank"] and not c.endswith("% of best)")]
    if not metrics:
        return None
    model_data = df[df["Model"].isin(models)]
    if len(model_data) == 0:
        return None
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, polar=True)
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_rlabel_position(0)
    ax.set_rticks([0.25, 0.5, 0.75]); ax.set_yticklabels(["0.25", "0.5", "0.75"], color="gray", fontsize=8)
    ax.set_ylim(0, 1)
    for model in models:
        model_row = model_data[model_data["Model"] == model]
        if len(model_row) == 0: continue
        values = []
        for metric in metrics:
            val = pd.to_numeric(model_row[metric].values[0], errors="coerce") if metric in model_row else 0
            max_val = pd.to_numeric(df[metric], errors="coerce").max()
            values.append(float(val)/float(max_val) if pd.notna(val) and pd.notna(max_val) and max_val > 0 else 0)
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=model); ax.fill(angles, values, alpha=0.1)
    plt.legend(loc="lower left", bbox_to_anchor=(0.1, 0.1))
    plt.title("Model Comparison Across All Metrics", size=11, y=1.1)
    plt.savefig("radar_chart.pdf", format="pdf")
    return fig

def create_leaderboard_app():
    results = load_results("./eval-results")

    main_df = create_dataframe(results, MAIN_BENCHMARKS)
    main_df = calculate_average_rank(main_df)

    detailed_df = create_dataframe(results, ALL_BENCHMARKS)
    _uk_names = [cfg["name"] for cfg in {**MAIN_BENCHMARKS, **MMLU_BENCHMARKS, **FLORES_BENCHMARKS, **LONG_FLORES_BENCHMARKS}.values()]
    detailed_df = calculate_average_rank(detailed_df, include_columns=_uk_names)

    mmlu_df = create_dataframe(results, {"global_mmlu_full_uk": MAIN_BENCHMARKS["global_mmlu_full_uk"], **MMLU_BENCHMARKS})
    mmlu_df = calculate_average_rank(mmlu_df)

    flores_df = create_dataframe(results, {"flores_uk": MAIN_BENCHMARKS["flores_uk"], **FLORES_BENCHMARKS})
    flores_df = calculate_average_rank(flores_df)

    long_flores_df = create_dataframe(results, {"long_flores_uk": MAIN_BENCHMARKS["long_flores_uk"], **LONG_FLORES_BENCHMARKS})
    long_flores_df = calculate_average_rank(long_flores_df)

    with gr.Blocks(title="Ukrainian Language Evaluation Leaderboard") as app:
        gr.Markdown("# 🇺🇦 Ukrainian Language Evaluation Leaderboard")

        with gr.Tabs():
            with gr.TabItem("Main Leaderboard"):
                with gr.Row():
                    with gr.Column(scale=1):
                        main_sort_by = gr.Dropdown(
                            choices=["Model", "Average Rank"] + [c for c in main_df.columns if c not in ["Model","Average Rank"]],
                            value="Average Rank", label="Sort by")
                        main_sort_asc = gr.Checkbox(value=True, label="Sort Ascending (check for ranks, uncheck for scores)")
                        main_show_relative = gr.Checkbox(value=False, label="Show scores as percentage of best model")
                        refresh_btn = gr.Button("Refresh Data")
                main_table = gr.Dataframe(value=main_df.sort_values("Average Rank", ascending=True), interactive=False)

            with gr.TabItem("Detailed Benchmarks"):
                with gr.Row():
                    with gr.Column(scale=1):
                        benchmark_category = gr.Radio(
                            choices=["All Benchmarks","MMLU Categories","FLORES Translation Pairs","Long FLORES Translation Pairs","Leaderboard Group + PIQA"],
                            value="All Benchmarks", label="Benchmark Category")
                        detailed_sort_by = gr.Dropdown(
                            choices=["Model","Average Rank"] + [c for c in detailed_df.columns if c not in ["Model","Average Rank"]],
                            value="Average Rank", label="Sort by")
                        detailed_sort_asc = gr.Checkbox(value=True,label="Sort Ascending")
                        remove_dupes = gr.Checkbox(value=True,label="Remove Duplicates")
                detailed_table = gr.Dataframe(value=detailed_df.sort_values("Average Rank", ascending=True), interactive=False)

            with gr.TabItem("Model Comparison"):
                with gr.Row():
                    with gr.Column(scale=1):
                        model_selector = gr.Dropdown(
                            choices=main_df["Model"].tolist() if "Model" in main_df.columns else [],
                            value=main_df["Model"].iloc[:2].tolist() if "Model" in main_df.columns and len(main_df)>=2 else [],
                            multiselect=True, label="Select Models to Compare")
                        compare_btn = gr.Button("Compare Models")
                comparison_chart = gr.Plot(label="Model Comparison Radar Chart")
                comparison_table = gr.Dataframe(label="Detailed Comparison")

            with gr.TabItem("Visualizations"):
                with gr.Row():
                    metric_selector = gr.Dropdown(
                        choices=[c for c in main_df.columns if c not in ["Model","Average Rank"]],
                        value=main_df.columns[1] if len(main_df.columns)>1 else None,
                        label="Select Metric to Visualize")
                    viz_btn = gr.Button("Generate Visualization")
                metric_plot = gr.Plot(label="Benchmark Performance")

        def update_main_table(sort_by, sort_asc, show_relative):
            df = main_df.copy()
            if show_relative: df = create_relative_scores(df)
            if sort_by in df.columns: df = df.sort_values(sort_by, ascending=sort_asc)
            return df

        def update_detailed_table(category, sort_by, sort_asc, remove_duplicates):
            if category == "All Benchmarks": df = detailed_df.copy()
            elif category == "MMLU Categories": df = mmlu_df.copy()
            elif category == "FLORES Translation Pairs": df = flores_df.copy()
            elif category == "Long FLORES Translation Pairs": df = long_flores_df.copy()
            elif category == "Leaderboard Group + PIQA":
                cols = ["Model"] + [cfg["name"] for _,cfg in {**LEADERBOARD_GROUP_BENCHMARKS,**PIQA_BENCHMARKS}.items()]
                base = detailed_df.copy()
                for _,cfg in {**LEADERBOARD_GROUP_BENCHMARKS,**PIQA_BENCHMARKS}.items():
                    pretty = cfg["name"]
                    if pretty not in base.columns: base[pretty]=np.nan
                df = base[cols]
                drop_cols = [c for c in df.columns if c!="Model" and df[c].isna().all()]
                if drop_cols: df = df.drop(columns=drop_cols)
                if "Average Rank" in df.columns: df = df.drop(columns=["Average Rank"])
            else: df = detailed_df.copy()
            if remove_duplicates and "Model" in df.columns: df=df.drop_duplicates(subset=["Model"])
            if sort_by in df.columns: df=df.sort_values(sort_by,ascending=sort_asc)
            return df

        def update_comparison(models):
            if not models: return None, pd.DataFrame()
            chart=create_radar_chart(main_df,models)
            table=main_df[main_df["Model"].isin(models)].copy()
            return chart,table

        def update_visualization(metric):
            if not metric: return None
            return create_bar_chart(main_df,metric)

        def refresh_data():
            nonlocal results, main_df, detailed_df, mmlu_df, flores_df, long_flores_df
            results=load_results()
            main_df=create_dataframe(results,MAIN_BENCHMARKS); main_df=calculate_average_rank(main_df)
            detailed_df=create_dataframe(results,ALL_BENCHMARKS)
            _uk_names=[cfg["name"] for cfg in {**MAIN_BENCHMARKS,**MMLU_BENCHMARKS,**FLORES_BENCHMARKS,**LONG_FLORES_BENCHMARKS}.values()]
            detailed_df=calculate_average_rank(detailed_df,include_columns=_uk_names)
            mmlu_df=create_dataframe(results,{"global_mmlu_full_uk":MAIN_BENCHMARKS["global_mmlu_full_uk"],**MMLU_BENCHMARKS}); mmlu_df=calculate_average_rank(mmlu_df)
            flores_df=create_dataframe(results,{"flores_uk":MAIN_BENCHMARKS["flores_uk"],**FLORES_BENCHMARKS}); flores_df=calculate_average_rank(flores_df)
            long_flores_df=create_dataframe(results,{"long_flores_uk":MAIN_BENCHMARKS["long_flores_uk"],**LONG_FLORES_BENCHMARKS}); long_flores_df=calculate_average_rank(long_flores_df)
            model_list=main_df["Model"].tolist() if "Model" in main_df.columns else []
            return main_df.sort_values("Average Rank",ascending=True),gr.Dropdown.update(choices=model_list)

        main_sort_by.change(fn=update_main_table,inputs=[main_sort_by,main_sort_asc,main_show_relative],outputs=main_table)
        main_sort_asc.change(fn=update_main_table,inputs=[main_sort_by,main_sort_asc,main_show_relative],outputs=main_table)
        main_show_relative.change(fn=update_main_table,inputs=[main_sort_by,main_sort_asc,main_show_relative],outputs=main_table)
        refresh_btn.click(fn=refresh_data,inputs=[],outputs=[main_table,model_selector])
        benchmark_category.change(fn=update_detailed_table,inputs=[benchmark_category,detailed_sort_by,detailed_sort_asc,remove_dupes],outputs=detailed_table)
        detailed_sort_by.change(fn=update_detailed_table,inputs=[benchmark_category,detailed_sort_by,detailed_sort_asc,remove_dupes],outputs=detailed_table)
        detailed_sort_asc.change(fn=update_detailed_table,inputs=[benchmark_category,detailed_sort_by,detailed_sort_asc,remove_dupes],outputs=detailed_table)
        remove_dupes.change(fn=update_detailed_table,inputs=[benchmark_category,detailed_sort_by,detailed_sort_asc,remove_dupes],outputs=detailed_table)
        compare_btn.click(fn=update_comparison,inputs=[model_selector],outputs=[comparison_chart,comparison_table])
        viz_btn.click(fn=update_visualization,inputs=[metric_selector],outputs=[metric_plot])
    return app

if __name__=="__main__":
    app=create_leaderboard_app()
    app.launch()
