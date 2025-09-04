import os
import json
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr
from typing import Dict, List, Any, Tuple, Optional
import argparse

# Define the key benchmarks to track from the JSON results file
MAIN_BENCHMARKS = {
    "belebele_ukr_Cyrl": {"metric": "acc", "name": "Belebele Ukrainian"},
    "global_mmlu_full_uk": {"metric": "acc", "name": "MMLU Ukrainian"},
    "flores_uk": {"metric": "bleu", "name": "FLORES Ukrainian"},
    "long_flores_uk": {"metric": "bleu", "name": "Long FLORES Ukrainian"},
    "squad_uk": {"metric": "f1", "name": "SQuAD Ukrainian"},
    "xlsum_uk": {"metric": "bleu", "name": "XLSum Ukrainian"},
    "arc_easy_uk": {"metric": "acc_norm", "name": "ARC-Easy (uk)"},
    "arc_challenge_uk": {"metric": "acc_norm", "name": "ARC-Challenge (uk)"},
    "triviaqa_uk": {"metric": "exact_match", "name": "TriviaQA (uk)"},
    "zno_uk_geography": {"metric": "exact", "name": "ZNO Geography (uk)"},
    "zno_uk_history": {"metric": "exact", "name": "ZNO History (uk)"},
    "zno_uk_language_and_literature": {"metric": "exact", "name": "ZNO Lang & Lit (uk)"},
    "zno_uk_math": {"metric": "exact", "name": "ZNO Math (uk)"},
    "zno_average": {"metric": "zno_average", "name": "ZNO Average"},
    "gsm8k_uk": {"metric": "exact_match", "name": "GSM8K (uk)"},
    "winogrande_uk": {"metric": "acc", "name": "Winogrande (uk)"},
    "hellaswag_uk": {"metric": "acc_norm", "name": "HellaSwag (uk)"},
    "ifeval_uk": {"metric": "prompt_level_strict_acc", "name": "IfEval (uk)"}
}

# MMLU Category benchmarks
MMLU_BENCHMARKS = {
    "global_mmlu_full_uk_humanities": {"metric": "acc", "name": "MMLU - Humanities"},
    "global_mmlu_full_uk_stem": {"metric": "acc", "name": "MMLU - STEM"},
    "global_mmlu_full_uk_social_sciences": {
        "metric": "acc",
        "name": "MMLU - Social Sciences",
    },
    "global_mmlu_full_uk_other": {"metric": "acc", "name": "MMLU - Other"},
}

# FLORES Language Pair benchmarks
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

# Long FLORES Language Pair benchmarks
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


# Combine all benchmarks for detailed view
ALL_BENCHMARKS = {
    **MAIN_BENCHMARKS,
    **MMLU_BENCHMARKS,
    **FLORES_BENCHMARKS,
    **LONG_FLORES_BENCHMARKS
}


def extract_model_name(file_path: str) -> str:
    """Extract model name from the file path."""
    # Format: eval-results/<model_name>/results_*.json
    parts = file_path.split(os.sep)
    if len(parts) >= 2:
        return parts[-2]  # The second-to-last element should be the model name
    return os.path.basename(file_path).replace("results_", "").replace(".json", "")


def load_results(results_dir: str = "eval-results") -> List[Dict[str, Any]]:
    """Load all results from JSON files in the results directory."""
    all_results = []

    # Find all results files
    pattern = os.path.join(results_dir, "**", "results*.json")
    result_files = glob.glob(pattern, recursive=True)

    if not result_files:
        print(f"No result files found in {results_dir}")
        # Create a sample result for demonstration if no files found
        return [{"model_name": "No models found - Add files to eval-results directory"}]

    # Group files by model name and select the best one for each model
    model_files = {}
    for file_path in result_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Extract model name
            parent_folder = os.path.basename(
                os.path.dirname(os.path.dirname(file_path))
            )
            model_name = data.get(
                "model_name",
                extract_model_name(file_path),
            )
            model_name = os.path.join(parent_folder, model_name)

            # Count how many of our target benchmarks are available in this file
            available_benchmarks = 0
            if "results" in data:
                for benchmark in MAIN_BENCHMARKS.keys():
                    if benchmark in data["results"]:
                        available_benchmarks += 1

            # Store file info with modification time and benchmark count
            file_mtime = os.path.getmtime(file_path)
            
            # Select file based on: 1) Most benchmarks available, 2) Latest if tied
            should_select = False
            if model_name not in model_files:
                should_select = True
            elif available_benchmarks > model_files[model_name]['benchmark_count']:
                should_select = True
            elif (available_benchmarks == model_files[model_name]['benchmark_count'] and 
                  file_mtime > model_files[model_name]['mtime']):
                should_select = True
            
            if should_select:
                model_files[model_name] = {
                    'file_path': file_path,
                    'mtime': file_mtime,
                    'data': data,
                    'benchmark_count': available_benchmarks
                }
                print(f"Selected file for {model_name}: {os.path.basename(file_path)} ({available_benchmarks} benchmarks)")

        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue

    # Process only the latest file for each model
    for model_name, file_info in model_files.items():
        try:
            data = file_info['data']
            
            # Extract relevant metrics
            model_results = {"model_name": model_name}

            # Process all benchmark categories
            for benchmark_dict in [ALL_BENCHMARKS]:
                for benchmark, config in benchmark_dict.items():
                    metric = config["metric"]
                    # Check if benchmark exists in results
                    if benchmark in data.get("results", {}):
                        result = data["results"][benchmark]
                        # Handle different metric formats in the JSON
                        if f"{metric},none" in result:
                            model_results[benchmark] = result[f"{metric},none"]
                        elif metric in result:
                            model_results[metric] = result[metric]

            # Calculate ZNO average if all ZNO benchmarks are available
            zno_benchmarks = [b for b in model_results.keys() if b.startswith("zno_uk_")]
            if len(zno_benchmarks) >= 2:  # We expect at least 2 ZNO benchmarks
                zno_values = [model_results[b] for b in zno_benchmarks if isinstance(model_results[b], (int, float))]
                if zno_values:
                    model_results["zno_average"] = sum(zno_values) / len(zno_values)

            all_results.append(model_results)

        except Exception as e:
            print(f"Error processing {model_name}: {e}")
            continue

    return all_results


def create_dataframe(
    results: List[Dict[str, Any]],
    benchmark_set: Dict[str, Dict],
    normalize_scores: bool = True,
) -> pd.DataFrame:
    """Create a DataFrame from the results with the specified benchmarks."""
    if not results:
        return pd.DataFrame(columns=["Model"])

    df = pd.DataFrame(results)

    # Prepare list of columns to include
    columns = ["model_name"]
    column_mapping = {"model_name": "Model"}

    # Add benchmarks that exist in the results
    for benchmark, config in benchmark_set.items():
        if benchmark in df.columns:
            columns.append(benchmark)
            column_mapping[benchmark] = config["name"]

    # Filter columns that exist
    existing_columns = [col for col in columns if col in df.columns]

    # Create the dataframe with selected columns
    if len(existing_columns) <= 1:  # Only model_name column exists
        return pd.DataFrame({"Model": df["model_name"]})

    result_df = df[existing_columns].rename(columns=column_mapping)

    # Normalize scores for better readability if requested
    if normalize_scores:
        for col in result_df.columns:
            if col != "Model":
                # Check if values are in [0,1] range (except for BLEU which might be higher)
                if (
                    col.startswith("MMLU")
                    or col == "Belebele Ukrainian"
                    or col == "SQuAD Ukrainian"
                    or col == "ZNO Average"
                ) and result_df[col].mean() < 1:
                    result_df[col] = (result_df[col] * 100).round(2)
                else:
                    result_df[col] = result_df[col].round(2)

    return result_df


def calculate_average_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate the average rank of each model across all metrics."""
    if len(df.columns) <= 1:  # Only Model column
        return df

    # Get metric columns (all except Model)
    metric_columns = [col for col in df.columns if col != "Model"]

    # Calculate ranks for each metric (higher is better)
    for col in metric_columns:
        rank_col = f"{col}_rank"
        df[rank_col] = df[col].rank(ascending=False, method="min")

    # Calculate average rank
    rank_columns = [f"{col}_rank" for col in metric_columns]
    df["Average Rank"] = df[rank_columns].mean(axis=1).round(2)

    # Drop individual rank columns
    df = df.drop(columns=rank_columns)

    return df


def create_relative_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Convert scores to percentage of best score in each category."""
    if len(df.columns) <= 1:  # Only Model column
        return df

    result_df = df.copy()

    # Get metric columns (all except Model and Average Rank)
    metric_columns = [
        col for col in df.columns if col != "Model" and col != "Average Rank"
    ]

    # Calculate relative scores
    for col in metric_columns:
        max_val = df[col].max()
        if max_val > 0:
            result_df[f"{col} (% of best)"] = (df[col] / max_val * 100).round(1)
            # Remove the original column
            result_df = result_df.drop(columns=[col])

    return result_df


def create_bar_chart(df: pd.DataFrame, metric: str) -> Optional[plt.Figure]:
    """Create a bar chart for a specific metric."""
    if metric not in df.columns or len(df) == 0:
        return None

    # Sort by the metric (descending)
    sorted_df = df.sort_values(metric, ascending=False)

    # Create the plot
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(x="Model", y=metric, data=sorted_df)
    plt.title(f"Model Performance: {metric}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    return plt.gcf()


def create_radar_chart(df: pd.DataFrame, models: List[str]) -> Optional[plt.Figure]:
    """Create a radar chart comparing selected models across all metrics."""
    if len(models) == 0 or len(df) == 0:
        return None

    # Get metric columns (all except Model and Average Rank)
    metrics = [
        col
        for col in df.columns
        if col != "Model" and col != "Average Rank" and not col.endswith("% of best)")
    ]
    if not metrics:
        return None

    # Filter for selected models
    model_data = df[df["Model"].isin(models)]
    if len(model_data) == 0:
        return None

    # Set up the radar chart
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, polar=True)

    # Number of variables
    N = len(metrics)

    # Compute angle for each axis
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the loop

    # Set ticks for each angle
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=8)

    # Draw y-axis lines
    ax.set_rlabel_position(0)
    ax.set_rticks([0.25, 0.5, 0.75])  # Less cluttered
    ax.set_yticklabels(["0.25", "0.5", "0.75"], color="gray", fontsize=8)
    ax.set_ylim(0, 1)

    # Add plots for each model
    for i, model in enumerate(models):
        model_row = model_data[model_data["Model"] == model]
        if len(model_row) == 0:
            continue

        # Get values and normalize
        values = []
        for metric in metrics:
            if metric in model_row:
                val = model_row[metric].values[0]
                # Normalize between 0 and 1
                max_val = df[metric].max()
                if max_val > 0:
                    values.append(val / max_val)
                else:
                    values.append(0)
            else:
                values.append(0)

        # Close the loop
        values += values[:1]

        # Plot
        ax.plot(angles, values, linewidth=2, label=model)
        ax.fill(angles, values, alpha=0.1)

    # Add legend
    plt.legend(loc="lower left", bbox_to_anchor=(0.1, 0.1))

    plt.title("Model Comparison Across All Metrics", size=11, y=1.1)

    # save to svg
    plt.savefig("radar_chart.pdf", format="pdf")

    return fig


def create_leaderboard_app(args):
    """Create the Gradio app for the Ukrainian language evaluation leaderboard."""
    # Load all results
    results = load_results(args.results_dir)

    # Create initial dataframes
    main_df = create_dataframe(results, MAIN_BENCHMARKS)
    main_df = calculate_average_rank(main_df)

    # Create all benchmarks dataframe for detailed view
    detailed_df = create_dataframe(results, ALL_BENCHMARKS)
    detailed_df = calculate_average_rank(detailed_df)

    # Create specialized category dataframes
    mmlu_df = create_dataframe(
        results,
        {
            **{"global_mmlu_full_uk": MAIN_BENCHMARKS["global_mmlu_full_uk"]},
            **MMLU_BENCHMARKS,
        },
    )
    mmlu_df = calculate_average_rank(mmlu_df)

    flores_df = create_dataframe(
        results, {**{"flores_uk": MAIN_BENCHMARKS["flores_uk"]}, **FLORES_BENCHMARKS}
    )
    flores_df = calculate_average_rank(flores_df)

    long_flores_df = create_dataframe(
        results,
        {
            **{"long_flores_uk": MAIN_BENCHMARKS["long_flores_uk"]},
            **LONG_FLORES_BENCHMARKS,
        },
    )
    long_flores_df = calculate_average_rank(long_flores_df)

    # Define UI
    with gr.Blocks(title="Ukrainian Language Evaluation Leaderboard") as app:
        gr.Markdown("# 🇺🇦 Ukrainian Language Evaluation Leaderboard")
        gr.Markdown(
            "This leaderboard shows evaluation results for language models on Ukrainian language benchmarks."
        )
        gr.Markdown(
            "💡 **Tip**: The model names column is pinned to the left for easy comparison when scrolling through many columns."
        )

        with gr.Tabs():
            # Main leaderboard tab
            with gr.TabItem("Main Leaderboard"):
                with gr.Row():
                    with gr.Column(scale=1):
                        main_sort_by = gr.Dropdown(
                            choices=["Model", "Average Rank"]
                            + [
                                col
                                for col in main_df.columns
                                if col != "Model" and col != "Average Rank"
                            ],
                            value="Average Rank",
                            label="Sort by",
                        )
                        main_sort_asc = gr.Checkbox(
                            value=True,
                            label="Sort Ascending (check for ranks, uncheck for scores)",
                        )
                        main_show_relative = gr.Checkbox(
                            value=False, label="Show scores as percentage of best model"
                        )
                        refresh_btn = gr.Button("Refresh Data")

                main_table = gr.Dataframe(
                    value=main_df.sort_values("Average Rank", ascending=True),
                    interactive=False,
                    max_height=1500,
                    pinned_columns=1,  # Pin the first column (Model names)
                )

                gr.Markdown(
                    """
                ## Main Benchmarks
                
                - **Belebele Ukrainian**: Multiple-choice reading comprehension in Ukrainian (accuracy)
                - **MMLU Ukrainian**: Massive Multitask Language Understanding benchmark in Ukrainian (accuracy)
                - **FLORES Ukrainian**: Machine translation benchmark (BLEU score)
                - **Long FLORES Ukrainian**: Translation of longer text passages (BLEU score)
                - **SQuAD Ukrainian**: Question answering benchmark (F1 score)
                - **XLSum Ukrainian**: Cross-lingual summarization (BLEU score)
                
                The **Average Rank** is calculated as the average of a model's ranks across all available benchmarks.
                """
                )

            # Detailed comparison tab
            with gr.TabItem("Detailed Benchmarks"):
                with gr.Row():
                    with gr.Column(scale=1):
                        benchmark_category = gr.Radio(
                            choices=[
                                "All Benchmarks",
                                "MMLU Categories",
                                "FLORES Translation Pairs",
                                "Long FLORES Translation Pairs",
                            ],
                            value="All Benchmarks",
                            label="Benchmark Category",
                        )
                        detailed_sort_by = gr.Dropdown(
                            choices=["Model", "Average Rank"]
                            + [
                                col
                                for col in detailed_df.columns
                                if col != "Model" and col != "Average Rank"
                            ],
                            value="Average Rank",
                            label="Sort by",
                        )
                        detailed_sort_asc = gr.Checkbox(
                            value=True, label="Sort Ascending"
                        )
                        remove_dupes = gr.Checkbox(
                            value=True, label="Remove Duplicates"
                        )

                detailed_table = gr.Dataframe(
                    value=detailed_df.sort_values("Average Rank", ascending=True),
                    interactive=False,
                    max_height=1500,
                    pinned_columns=1,  # Pin the first column (Model names)
                )

                gr.Markdown(
                    """
                ## Detailed Benchmarks
                
                Select a benchmark category to see specific detailed results:
                
                - **All Benchmarks**: Shows all available benchmark results
                - **MMLU Categories**: Breaks down MMLU performance by category (Humanities, STEM, etc.)
                - **FLORES Translation Pairs**: Shows specific language pair translation performance
                - **Long FLORES Translation Pairs**: Translation performance on longer texts
                """
                )

            # Model comparison tab
            with gr.TabItem("Model Comparison"):
                with gr.Row():
                    with gr.Column(scale=1):
                        model_selector = gr.Dropdown(
                            choices=(
                                main_df["Model"].tolist()
                                if "Model" in main_df.columns
                                else []
                            ),
                            value=(
                                main_df["Model"].iloc[:2].tolist()
                                if "Model" in main_df.columns and len(main_df) >= 2
                                else []
                            ),
                            multiselect=True,
                            label="Select Models to Compare",
                        )
                        compare_btn = gr.Button("Compare Models")

                with gr.Row():
                    comparison_chart = gr.Plot(label="Model Comparison Radar Chart")

                with gr.Row():
                    comparison_table = gr.Dataframe(
                        max_height=1500,
                        label="Detailed Comparison",
                        pinned_columns=1,  # Pin the first column (Model names)
                    )

            # Visualization tab
            with gr.TabItem("Visualizations"):
                with gr.Row():
                    metric_selector = gr.Dropdown(
                        choices=[
                            col
                            for col in main_df.columns
                            if col != "Model" and col != "Average Rank"
                        ],
                        value=main_df.columns[1] if len(main_df.columns) > 1 else None,
                        label="Select Metric to Visualize",
                    )
                    viz_btn = gr.Button("Generate Visualization")

                with gr.Row():
                    metric_plot = gr.Plot(label="Benchmark Performance")

                gr.Markdown(
                    """
                ## Visualizations
                
                Select a metric to generate a bar chart showing the performance of all models on that specific benchmark.
                """
                )

        # Update functions
        def update_main_table(sort_by, sort_asc, show_relative):
            df = main_df.copy()

            if show_relative:
                df = create_relative_scores(df)

            if sort_by in df.columns:
                df = df.sort_values(sort_by, ascending=sort_asc)

            return df

        def update_detailed_table(category, sort_by, sort_asc, remove_duplicates):
            if category == "All Benchmarks":
                df = detailed_df.copy()
            elif category == "MMLU Categories":
                df = mmlu_df.copy()
            elif category == "FLORES Translation Pairs":
                df = flores_df.copy()
            elif category == "Long FLORES Translation Pairs":
                df = long_flores_df.copy()
            else:
                df = detailed_df.copy()

            if remove_duplicates and "Model" in df.columns:
                # Keep only the first occurrence of each model
                df = df.drop_duplicates(subset=["Model"])

            if sort_by in df.columns:
                df = df.sort_values(sort_by, ascending=sort_asc)

            return df

        def update_comparison(models):
            if not models or len(models) == 0:
                return None, pd.DataFrame()

            # Create comparison chart
            chart = create_radar_chart(main_df, models)

            # Create comparison table
            table = main_df[main_df["Model"].isin(models)].copy()

            return chart, table

        def update_visualization(metric):
            if not metric:
                return None

            chart = create_bar_chart(main_df, metric)
            return chart

        def refresh_data():
            nonlocal results, main_df, detailed_df, mmlu_df, flores_df, long_flores_df
            results = load_results()

            # Recreate all dataframes
            main_df = create_dataframe(results, MAIN_BENCHMARKS)
            main_df = calculate_average_rank(main_df)

            detailed_df = create_dataframe(results, ALL_BENCHMARKS)
            detailed_df = calculate_average_rank(detailed_df)

            mmlu_df = create_dataframe(
                results,
                {
                    **{"global_mmlu_full_uk": MAIN_BENCHMARKS["global_mmlu_full_uk"]},
                    **MMLU_BENCHMARKS,
                },
            )
            mmlu_df = calculate_average_rank(mmlu_df)

            flores_df = create_dataframe(
                results,
                {**{"flores_uk": MAIN_BENCHMARKS["flores_uk"]}, **FLORES_BENCHMARKS},
            )
            flores_df = calculate_average_rank(flores_df)

            long_flores_df = create_dataframe(
                results,
                {
                    **{"long_flores_uk": MAIN_BENCHMARKS["long_flores_uk"]},
                    **LONG_FLORES_BENCHMARKS,
                },
            )
            long_flores_df = calculate_average_rank(long_flores_df)

            # Update dropdown choices
            model_list = main_df["Model"].tolist() if "Model" in main_df.columns else []

            # Return updated table and dropdown
            return (
                main_df.sort_values("Average Rank", ascending=True),
                gr.Dropdown.update(choices=model_list),
            )

        # Connect event handlers
        main_sort_by.change(
            fn=update_main_table,
            inputs=[main_sort_by, main_sort_asc, main_show_relative],
            outputs=main_table,
        )

        main_sort_asc.change(
            fn=update_main_table,
            inputs=[main_sort_by, main_sort_asc, main_show_relative],
            outputs=main_table,
        )

        main_show_relative.change(
            fn=update_main_table,
            inputs=[main_sort_by, main_sort_asc, main_show_relative],
            outputs=main_table,
        )

        refresh_btn.click(
            fn=refresh_data,
            inputs=[],
            outputs=[main_table, model_selector],
        )

        benchmark_category.change(
            fn=update_detailed_table,
            inputs=[
                benchmark_category,
                detailed_sort_by,
                detailed_sort_asc,
                remove_dupes,
            ],
            outputs=detailed_table,
        )

        detailed_sort_by.change(
            fn=update_detailed_table,
            inputs=[
                benchmark_category,
                detailed_sort_by,
                detailed_sort_asc,
                remove_dupes,
            ],
            outputs=detailed_table,
        )

        detailed_sort_asc.change(
            fn=update_detailed_table,
            inputs=[
                benchmark_category,
                detailed_sort_by,
                detailed_sort_asc,
                remove_dupes,
            ],
            outputs=detailed_table,
        )

        remove_dupes.change(
            fn=update_detailed_table,
            inputs=[
                benchmark_category,
                detailed_sort_by,
                detailed_sort_asc,
                remove_dupes,
            ],
            outputs=detailed_table,
        )

        compare_btn.click(
            fn=update_comparison,
            inputs=[model_selector],
            outputs=[comparison_chart, comparison_table],
        )

        viz_btn.click(
            fn=update_visualization, inputs=[metric_selector], outputs=[metric_plot]
        )

        # Footer
        gr.Markdown(
            """
        ## About
        
        This leaderboard displays performance metrics for language models on Ukrainian language benchmarks. 
        The data comes from evaluation results stored in `eval-results/<model_name>/results*.json`.
        
        ### How to Use
        
        - **Main Leaderboard**: View performance on core benchmarks
        - **Detailed Benchmarks**: Explore performance on specific benchmark categories
        - **Model Comparison**: Compare multiple models with radar charts
        - **Visualizations**: Generate bar charts for specific metrics
        
        Sort tables by any metric and adjust display options using the controls.
        """
        )

    return app


# Run the app when the script is executed
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ukrainian Language Evaluation Leaderboard")
    #error: the following arguments are required: results_dir

    parser.add_argument(
        "--results_dir", type=str, default="./eval-results", help="Directory containing evaluation results")
    args = parser.parse_args()

    app = create_leaderboard_app(args)
    app.launch()
