import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

from sklearn.preprocessing import label_binarize


class MetricsCalculator:

    def __init__(self, labels, text_widget=None):

        self.labels = labels
        self.text = text_widget  # Tkinter Text widget handle

        self.precision = []
        self.recall = []
        self.fscore = []
        self.accuracy = []

        self.metrics_df = pd.DataFrame(
            columns=[
                'Algorithm',
                'Accuracy',
                'Precision',
                'Recall',
                'F1-Score'
            ]
        )

        self.class_report_df = pd.DataFrame()

        self.class_performance_dfs = {}

        # Create results directory
        if not os.path.exists('results'):
            os.makedirs('results')


    # =========================================================
    # CALCULATE METRICS
    # =========================================================
    def calculate_metrics(
        self,
        algorithm,
        predict,
        y_test,
        y_score=None
    ):

        categories = self.labels

        # Convert predictions/test labels to numpy
        predict = np.asarray(predict)
        y_test = np.asarray(y_test)

        # =====================================================
        # OVERALL METRICS
        # =====================================================

        a = accuracy_score(
            y_test,
            predict
        ) * 100

        p = precision_score(
            y_test,
            predict,
            average='macro',
            zero_division=0
        ) * 100

        r = recall_score(
            y_test,
            predict,
            average='macro',
            zero_division=0
        ) * 100

        f = f1_score(
            y_test,
            predict,
            average='macro',
            zero_division=0
        ) * 100

        self.accuracy.append(a)
        self.precision.append(p)
        self.recall.append(r)
        self.fscore.append(f)

        # =====================================================
        # SAVE OVERALL METRICS
        # =====================================================

        metrics_entry = pd.DataFrame({
            'Algorithm': [algorithm],
            'Accuracy': [a],
            'Precision': [p],
            'Recall': [r],
            'F1-Score': [f]
        })

        self.metrics_df = pd.concat(
            [
                self.metrics_df,
                metrics_entry
            ],
            ignore_index=True
        )

        # =====================================================
        # PRINT METRICS TO TKINTER
        # =====================================================

        if self.text:

            self.text.insert(
                'end',
                f"{algorithm} Accuracy  : {a:.4f}\n"
            )

            self.text.insert(
                'end',
                f"{algorithm} Precision : {p:.4f}\n"
            )

            self.text.insert(
                'end',
                f"{algorithm} Recall    : {r:.4f}\n"
            )

            self.text.insert(
                'end',
                f"{algorithm} FScore    : {f:.4f}\n\n"
            )

        # =====================================================
        # PRINT METRICS TO CONSOLE
        # =====================================================

        print(
            f"{algorithm} Accuracy  : {a:.4f}"
        )

        print(
            f"{algorithm} Precision : {p:.4f}"
        )

        print(
            f"{algorithm} Recall    : {r:.4f}"
        )

        print(
            f"{algorithm} FScore    : {f:.4f}\n"
        )

        # =====================================================
        # CONFUSION MATRIX
        # =====================================================

        # Numeric labels for confusion matrix
        try:
            category_values = list(range(len(categories)))

            conf_matrix = confusion_matrix(
                y_test,
                predict,
                labels=category_values
            )

        except Exception:

            conf_matrix = confusion_matrix(
                y_test,
                predict
            )

        # =====================================================
        # CLASSIFICATION REPORT
        # =====================================================

        try:

            CR = classification_report(
                y_test,
                predict,
                labels=list(range(len(categories))),
                target_names=[
                    str(c)
                    for c in categories
                ],
                output_dict=True,
                zero_division=0
            )

        except Exception:

            CR = classification_report(
                y_test,
                predict,
                target_names=[
                    str(c)
                    for c in categories
                ],
                output_dict=True,
                zero_division=0
            )

        # =====================================================
        # CLASSIFICATION REPORT TO TKINTER
        # =====================================================

        if self.text:

            self.text.insert(
                'end',
                f"{algorithm} Classification Report\n"
            )

            try:

                report_text = classification_report(
                    y_test,
                    predict,
                    labels=list(range(len(categories))),
                    target_names=[
                        str(c)
                        for c in categories
                    ],
                    zero_division=0
                )

            except Exception:

                report_text = classification_report(
                    y_test,
                    predict,
                    target_names=[
                        str(c)
                        for c in categories
                    ],
                    zero_division=0
                )

            self.text.insert(
                'end',
                report_text + "\n"
            )

        # =====================================================
        # SAVE CLASSIFICATION REPORT
        # =====================================================

        cr_df = pd.DataFrame(CR).transpose()

        cr_df['Algorithm'] = algorithm

        self.class_report_df = pd.concat(
            [
                self.class_report_df,
                cr_df
            ],
            ignore_index=False
        )

        # =====================================================
        # PER-CLASS PERFORMANCE
        # =====================================================

        for category in categories:

            category_name = str(category)

            if category_name in CR:

                class_entry = pd.DataFrame({

                    'Algorithm': [algorithm],

                    'Precision': [
                        CR[category_name]['precision'] * 100
                    ],

                    'Recall': [
                        CR[category_name]['recall'] * 100
                    ],

                    'F1-Score': [
                        CR[category_name]['f1-score'] * 100
                    ],

                    'Support': [
                        CR[category_name]['support']
                    ]
                })

                if category_name not in self.class_performance_dfs:

                    self.class_performance_dfs[
                        category_name
                    ] = pd.DataFrame(
                        columns=[
                            'Algorithm',
                            'Precision',
                            'Recall',
                            'F1-Score',
                            'Support'
                        ]
                    )

                self.class_performance_dfs[
                    category_name
                ] = pd.concat(
                    [
                        self.class_performance_dfs[
                            category_name
                        ],
                        class_entry
                    ],
                    ignore_index=True
                )

        # =====================================================
        # CONFUSION MATRIX PLOT
        # =====================================================

        plt.figure(figsize=(8, 6))

        ax = sns.heatmap(
            conf_matrix,
            xticklabels=categories,
            yticklabels=categories,
            annot=True,
            cmap="viridis",
            fmt="g",
            cbar=False
        )

        ax.set_ylim(
            [0, len(categories)]
        )

        plt.title(
            algorithm + " Confusion Matrix",
            fontsize=14,
            pad=15
        )

        plt.ylabel(
            'True Class',
            fontsize=12
        )

        plt.xlabel(
            'Predicted Class',
            fontsize=12
        )

        plt.tight_layout()

        confusion_path = (
            "results/"
            + algorithm.replace(" ", "_")
            + "_confusion_matrix.png"
        )

        plt.savefig(
            confusion_path,
            dpi=300,
            bbox_inches='tight'
        )

        plt.show()

        plt.close()

        # =====================================================
        # ROC / AUC
        # =====================================================

        if y_score is not None:

            try:

                # Convert score to numpy
                y_score = np.asarray(y_score)

                # =================================================
                # CONVERT LABELS TO NUMERIC
                # =================================================

                if (
                    len(y_test) > 0
                    and isinstance(
                        y_test[0],
                        str
                    )
                ):

                    class_indices = {
                        str(c): i
                        for i, c in enumerate(categories)
                    }

                    y_test_num = np.array([
                        class_indices[str(y)]
                        for y in y_test
                    ])

                else:

                    y_test_num = np.asarray(
                        y_test,
                        dtype=int
                    )

                # =================================================
                # NUMBER OF CLASSES
                # =================================================

                n_categories = len(categories)

                # =================================================
                # BINARIZE LABELS
                # =================================================

                y_test_bin = label_binarize(
                    y_test_num,
                    classes=np.arange(
                        n_categories
                    )
                )

                # =================================================
                # BINARY CLASSIFICATION FIX
                # =================================================

                if (
                    n_categories == 2
                    and y_test_bin.shape[1] == 1
                ):

                    y_test_bin = np.column_stack(
                        [
                            1 - y_test_bin[:, 0],
                            y_test_bin[:, 0]
                        ]
                    )

                # =================================================
                # ENSURE SCORE IS 2D
                # =================================================

                if y_score.ndim == 1:

                    y_score = y_score.reshape(
                        -1,
                        1
                    )

                # =================================================
                # CHECK SAMPLE COUNT
                # =================================================

                if y_score.shape[0] != len(y_test):

                    print(
                        f"[WARNING] ROC skipped for "
                        f"{algorithm}: "
                        f"y_test samples = {len(y_test)}, "
                        f"y_score samples = "
                        f"{y_score.shape[0]}"
                    )

                    return

                # =================================================
                # MATCH NUMBER OF CLASSES
                # =================================================

                n_classes = min(
                    y_test_bin.shape[1],
                    y_score.shape[1]
                )

                y_test_bin = (
                    y_test_bin[:, :n_classes]
                )

                y_score = (
                    y_score[:, :n_classes]
                )

                # =================================================
                # ROC DICTIONARIES
                # =================================================

                fpr = {}
                tpr = {}
                roc_auc = {}

                # =================================================
                # ROC FOR EACH CLASS
                # =================================================

                for i in range(n_classes):

                    # Check whether both classes exist
                    if len(
                        np.unique(
                            y_test_bin[:, i]
                        )
                    ) < 2:

                        print(
                            f"[WARNING] ROC skipped "
                            f"for class {i} "
                            f"of {algorithm}: "
                            f"only one class present."
                        )

                        continue

                    fpr[i], tpr[i], _ = roc_curve(
                        y_test_bin[:, i],
                        y_score[:, i]
                    )

                    roc_auc[i] = auc(
                        fpr[i],
                        tpr[i]
                    )

                # =================================================
                # MICRO-AVERAGE ROC
                # =================================================

                if (
                    y_test_bin.size > 0
                    and y_score.size > 0
                    and y_test_bin.shape
                    == y_score.shape
                ):

                    fpr["micro"], tpr["micro"], _ = roc_curve(
                        y_test_bin.ravel(),
                        y_score.ravel()
                    )

                    roc_auc["micro"] = auc(
                        fpr["micro"],
                        tpr["micro"]
                    )

                # =================================================
                # PLOT ROC CURVES
                # =================================================

                if len(fpr) > 0:

                    plt.figure(
                        figsize=(10, 8)
                    )

                    # ---------------------------------------------
                    # CLASS ROC CURVES
                    # ---------------------------------------------

                    for i in range(n_classes):

                        if i in fpr:

                            if i < len(categories):

                                class_label = (
                                    categories[i]
                                )

                            else:

                                class_label = (
                                    f"Class {i}"
                                )

                            plt.plot(
                                fpr[i],
                                tpr[i],
                                label=(
                                    f"{class_label} "
                                    f"(AUC = "
                                    f"{roc_auc[i]:.2f})"
                                ),
                                linewidth=2
                            )

                    # ---------------------------------------------
                    # MICRO ROC
                    # ---------------------------------------------

                    if "micro" in fpr:

                        plt.plot(
                            fpr["micro"],
                            tpr["micro"],
                            linestyle='--',
                            linewidth=3,
                            label=(
                                "Micro-average "
                                f"(AUC = "
                                f"{roc_auc['micro']:.2f})"
                            )
                        )

                    # ---------------------------------------------
                    # RANDOM GUESS
                    # ---------------------------------------------

                    plt.plot(
                        [0, 1],
                        [0, 1],
                        'k--',
                        label='Random Guess'
                    )

                    plt.title(
                        f"{algorithm} ROC Curves "
                        "(One-vs-Rest)"
                    )

                    plt.xlabel(
                        "False Positive Rate"
                    )

                    plt.ylabel(
                        "True Positive Rate"
                    )

                    plt.legend(
                        loc="lower right"
                    )

                    plt.grid(True)

                    plt.tight_layout()

                    roc_path = (
                        "results/"
                        + algorithm.replace(
                            " ",
                            "_"
                        )
                        + "_roc_curve.png"
                    )

                    plt.savefig(
                        roc_path,
                        dpi=300,
                        bbox_inches='tight'
                    )

                    plt.show()

                    plt.close()

            except Exception as e:

                print(
                    f"[WARNING] ROC/AUC calculation "
                    f"failed for {algorithm}: {e}"
                )

        else:

            print(
                f"[INFO] Probability scores are "
                f"not available for {algorithm}. "
                "ROC/AUC skipped."
            )


    # =========================================================
    # PLOT CLASSIFICATION GRAPHS
    # =========================================================
    def plot_classification_graphs(self):

        # =====================================================
        # OVERALL CLASSIFIER PERFORMANCE
        # =====================================================

        if self.metrics_df.empty:

            print(
                "[WARNING] No metrics available "
                "for plotting."
            )

            return self.metrics_df

        melted_df = pd.melt(
            self.metrics_df,
            id_vars=['Algorithm'],
            value_vars=[
                'Accuracy',
                'Precision',
                'Recall',
                'F1-Score'
            ],
            var_name='Parameters',
            value_name='Value'
        )

        plt.figure(
            figsize=(12, 6)
        )

        ax = sns.barplot(
            x='Parameters',
            y='Value',
            hue='Algorithm',
            data=melted_df
        )

        plt.title(
            'Classifier Performance Comparison',
            fontsize=14,
            pad=10
        )

        plt.ylabel(
            'Score (%)',
            fontsize=12
        )

        plt.xlabel(
            'Metrics',
            fontsize=12
        )

        plt.xticks(
            rotation=0
        )

        plt.legend(
            title='Algorithms',
            bbox_to_anchor=(1.05, 1),
            loc='upper left'
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt='%.1f',
                padding=3
            )

        os.makedirs(
            'results',
            exist_ok=True
        )

        plt.tight_layout()

        plt.savefig(
            'results/classifier_performance.png',
            dpi=300,
            bbox_inches='tight'
        )

        plt.show()

        plt.close()

        # =====================================================
        # CLASS-SPECIFIC PERFORMANCE
        # =====================================================

        for class_name, class_df in (
            self.class_performance_dfs.items()
        ):

            if class_df.empty:

                continue

            melted_class_df = pd.melt(
                class_df,
                id_vars=['Algorithm'],
                value_vars=[
                    'Precision',
                    'Recall',
                    'F1-Score'
                ],
                var_name='Parameters',
                value_name='Value'
            )

            plt.figure(
                figsize=(12, 6)
            )

            ax = sns.barplot(
                x='Parameters',
                y='Value',
                hue='Algorithm',
                data=melted_class_df
            )

            plt.title(
                f'Class {class_name} '
                'Performance Comparison',
                fontsize=14,
                pad=10
            )

            plt.ylabel(
                'Score (%)',
                fontsize=12
            )

            plt.xlabel(
                'Metrics',
                fontsize=12
            )

            plt.xticks(
                rotation=0
            )

            plt.legend(
                title='Algorithms',
                bbox_to_anchor=(1.05, 1),
                loc='upper left'
            )

            for container in ax.containers:

                ax.bar_label(
                    container,
                    fmt='%.1f',
                    padding=3
                )

            plt.tight_layout()

            plt.savefig(
                f'results/class_{class_name}_performance.png',
                dpi=300,
                bbox_inches='tight'
            )

            plt.show()

            plt.close()

        # =====================================================
        # RETURN FORMATTED METRICS TABLE
        # =====================================================

        melted_df_new = self.metrics_df[
            [
                'Algorithm',
                'Accuracy',
                'Precision',
                'Recall',
                'F1-Score'
            ]
        ].copy()

        melted_df_new = melted_df_new.round(3)

        return melted_df_new