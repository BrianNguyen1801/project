import base64
import io
import zlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Screen Time, Wellness & Productivity Dashboard",
    page_icon="📊",
    layout="wide",
)

TOP_FEATURES = [
    "screen_time_hours",
    "stress_level_0_10",
    "mental_wellness_index_0_100",
    "sleep_hours",
    "leisure_screen_hours",
    "work_screen_hours",
]
MODEL_FEATURES = ["screen_time_hours", "sleep_hours", "stress_level_0_10"]
TARGET_COL = "productivity_0_100"

# Embedded ScreenTime vs MentalWellness.csv (zlib-compressed base64)
EMBEDDED_CSV_B64 = """
eNqFfduuHEly5PsC+yc5tXG/fMAsdh+0C0jQM9HqPisRYpMtkq3R/P2GmXlEZp3KzIPBNA6LpDMuHn4xN/f688fb
90+ff9t++de37V/fvv729n379uuvf/7xy8/P375uf/v2/d8//f7tt7ftx6/f396+fvr5+fe3T//27c/vP/R79rE+
+fL2+cef39+eP/zx5e3tj6ef/+PPX758/vn3T/5T3n78/P7248enL2//+fblk/vk3fbH92+//fnrz8//iT+CT9z2
9l9v33/9/OPt0++fv/758+3Hpz/Gmv/29vbv249vv37+5Yuk75/+/vb15/j0b29fvnyF9M9jW/9lsv77f/tn55zf
Ytz+59vvv3x52/76+x9fvv397bftH99+//bzbfPuUfuWHymN/8S8lUeJm9/6I24pPermQ93GH+EHkha20F6k/e+v
fxkL+jEOsT7S+Auxjh9c3NrD5S0O0ePXbatpCw+/5fIIJixu4998L+x//f1fvo9L6o/xV/zD9SGl9LGy1LiyIcA/
2lbq1rb4KCYpbSls/3Amx/uHj2NNuWC3uQ5JrQ9J4/jHMh0XN48qY3OU8k8///xtnOw6p/gIYUtYTYe4jGOTjPbI
m08Rwv0SVCDo/3z7+pd/+fz1l+9//x//9+e/DWX7p7cv/+8vby/7bFxe5CHXhzfB40oqfhgfZpNasckXqf/49vPz
9/1KywN39GhhnE7AfYxTHx/6raRxbD75DReb4viPpI5jLO+Obr/PcVceGpChJGX8clxKwM9bq+MiNt+GnJyWevQt
lOcTfJLVhqxxc/lR/LjWcaNpXHHZuoeupa5DbOOGJA7nm86vtUPJ3KONheDsqhaGcwtj29kN1YVMN7fp/cvK7MDG
BdRxVg6n1PAExpqG0Lbl/OjYJvQ1+LWmAEGmtP/89f11pkcvY10h45ghB+9v/Fy21iC5Nawsj8cwz2yoU/RT4Hu9
G38US2rQOPwwhEvthsLFDuWOU+n8kF6uHnp9tDJWMf5a1HHlTrUYPzqeU8Az25IbW5a0DGkXR+9oFfAyA1aWkxaV
oXFu/O9w7OMl5IuHGR/jxqmpnlpR8bLsYT7wgmAv2tpeHZdwY3kaduggbZx5GlvLJqzgCYWAA3vwQdlz8kPxzWac
Pswqu9F4TB4GDWc/ns449rFaD8UNfUkbWwnP+mVy2sM3GtEKhe/jiKAPY5kZtixA0Pgn2jz4MI6vXanDUKwCVYCE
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
DhjtyfdvFU0SzvaFkvsYNfBIRTBiTP//AZ8RgIo=
"""


@st.cache_data
def load_dataset() -> pd.DataFrame:
    csv_text = zlib.decompress(base64.b64decode(EMBEDDED_CSV_B64)).decode("utf-8")
    df = pd.read_csv(io.StringIO(csv_text))
    return df.drop(columns=["Unnamed: 15", "user_id"], errors="ignore")


def train_regression_model(df: pd.DataFrame, test_size: float, random_state: int):
    X = df[MODEL_FEATURES]
    y = df[[TARGET_COL]]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    metrics = {
        "train_r2": r2_score(y_train, train_pred),
        "test_r2": r2_score(y_test, test_pred),
        "train_mae": mean_absolute_error(y_train, train_pred),
        "test_mae": mean_absolute_error(y_test, test_pred),
        "test_mse": mean_squared_error(y_test, test_pred),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
    }

    return model, X_train, X_test, y_train, y_test, train_pred, test_pred, metrics


def main():
    st.title("📊 Screen Time, Mental Wellness & Productivity Analysis")
    st.caption(
        "Interactive visualization of exploratory charts and Linear Regression modeling "
        "from project.ipynb using the embedded ScreenTime vs MentalWellness dataset."
    )

    df = load_dataset()

    with st.sidebar:
        st.header("Model Settings")
        test_size = st.slider("Test Split Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
        random_state = st.number_input("Random State", min_value=0, value=42, step=1)

        st.divider()
        st.subheader("Chart Filters (EDA)")
        occupations = sorted(df["occupation"].dropna().unique().tolist())
        selected_occupations = st.multiselect(
            "Occupation", options=occupations, default=occupations
        )
        work_modes = sorted(df["work_mode"].dropna().unique().tolist())
        selected_work_modes = st.multiselect(
            "Work Mode", options=work_modes, default=work_modes
        )

    filtered_df = df[
        df["occupation"].isin(selected_occupations)
        & df["work_mode"].isin(selected_work_modes)
    ]

    tab_overview, tab_eda, tab_model, tab_predict = st.tabs(
        [
            "Dataset Overview",
            "Exploratory Charts",
            "Linear Regression & Diagnostics",
            "Predicted Values & Simulator",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Dataset Overview
    # ------------------------------------------------------------------
    with tab_overview:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", f"{len(df):,}")
        c2.metric("Filtered Rows", f"{len(filtered_df):,}")
        c3.metric("Features", f"{df.shape[1]}")
        c4.metric("Avg Productivity", f"{filtered_df[TARGET_COL].mean():.1f}")

        st.subheader("Data Preview")
        st.dataframe(filtered_df, use_container_width=True, height=340)

        col_left, col_right = st.columns([2, 1])
        with col_left:
            st.subheader("Summary Statistics")
            st.dataframe(filtered_df.describe().round(2), use_container_width=True)
        with col_right:
            st.subheader("Work Mode Distribution")
            mode_counts = (
                df["work_mode"]
                .value_counts()
                .sort_index()
                .rename_axis("work_mode")
                .reset_index(name="count")
            )
            st.dataframe(mode_counts, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Tab 2: Exploratory Charts (Correlation, Barplots, Scatterplots)
    # ------------------------------------------------------------------
    with tab_eda:
        if filtered_df.empty:
            st.info("No rows match the selected sidebar filters.")
        else:
            st.subheader("1. Correlation Matrix Heatmap")
            int_df = filtered_df.select_dtypes(include=["int", "int64", "int32", "float64"])
            corr_matrix = int_df.corr()
            fig_corr, ax_corr = plt.subplots(figsize=(10, 7))
            sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", ax=ax_corr)
            ax_corr.set_title("Feature Correlation Matrix")
            plt.tight_layout()
            st.pyplot(fig_corr)
            plt.close(fig_corr)

            st.subheader("2. Key Metrics by Occupation")
            fig_bar, axes_bar = plt.subplots(2, 3, figsize=(20, 10))
            axes_bar = axes_bar.flatten()
            for i, col in enumerate(TOP_FEATURES):
                ax = axes_bar[i]
                sns.barplot(data=filtered_df, hue="occupation", y=col, ax=ax)
                ax.set_title(col)
                for container in ax.containers:
                    ax.bar_label(container, fmt="%.1f", padding=3)
            plt.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

            with st.expander("Notebook Observations — Occupation & Screen Time"):
                st.markdown(
                    "- **Screen time & stress** move together: Students have the highest screen time and stress, followed closely by Employed individuals; Retired and Unemployed groups show noticeably lower levels.\n"
                    "- **Mental wellness** is inversely related to stress and screen time: Students score lowest, while Retired and Unemployed groups score highest (with wide individual variation).\n"
                    "- **Sleep hours** are fairly consistent across all occupation groups.\n"
                    "- **Leisure screen hours** consistently exceed **work screen hours** across every group."
                )

            st.subheader("3. Top Features vs. Productivity (0–100)")
            fig_scat, axes_scat = plt.subplots(2, 3, figsize=(20, 10))
            axes_scat = axes_scat.flatten()
            for i, col in enumerate(TOP_FEATURES):
                ax = axes_scat[i]
                sns.scatterplot(
                    data=filtered_df,
                    x=col,
                    y=TARGET_COL,
                    ax=ax,
                    color="purple",
                )
                ax.set_title(f"{col} vs. {TARGET_COL}")
            plt.tight_layout()
            st.pyplot(fig_scat)
            plt.close(fig_scat)

            with st.expander("Notebook Observations — Relationships with Productivity"):
                st.markdown(
                    "- Higher **total screen time**, **stress level**, and **leisure screen hours** are associated with lower productivity.\n"
                    "- Higher **mental wellness** and **sleep hours** are associated with higher productivity.\n"
                    "- **Work screen hours** shows no strong linear trend overall, though many individuals with very high work screen hours exhibit low productivity."
                )

    # ------------------------------------------------------------------
    # Fit Linear Regression Model (on full dataset to match notebook)
    # ------------------------------------------------------------------
    model, X_train, X_test, y_train, y_test, train_pred, test_pred, metrics = train_regression_model(
        df, test_size=test_size, random_state=int(random_state)
    )

    # ------------------------------------------------------------------
    # Tab 3: Linear Regression Parameters & Diagnostic Charts
    # ------------------------------------------------------------------
    with tab_model:
        st.subheader("Model Specification & Parameters")
        st.write(
            f"**Target:** `{TARGET_COL}` | **Predictors:** `{', '.join(MODEL_FEATURES)}` | "
            f"**Train/Test Split:** `{len(X_train)}` / `{len(X_test)}` rows"
        )

        intercept = float(model.intercept_[0])
        coefs = model.coef_[0]

        latex_terms = []
        for feat, coef in zip(MODEL_FEATURES, coefs):
            safe_feat = feat.replace("_", r"\_")
            latex_terms.append(rf"{coef:+.4f}\,\text{{{safe_feat}}}")
        st.latex(
            rf"\widehat{{\text{{productivity}}}} = {intercept:.4f} "
            + " ".join(latex_terms)
        )

        param_df = pd.DataFrame(
            {
                "Parameter": ["Intercept (β₀)"] + [f"Coefficient: {f}" for f in MODEL_FEATURES],
                "Value": [intercept] + [float(c) for c in coefs],
            }
        )
        st.dataframe(
            param_df.style.format({"Value": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Evaluation Metrics")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Train R²", f"{metrics['train_r2']:.3f}")
        m2.metric("Test R²", f"{metrics['test_r2']:.3f}")
        m3.metric("Train MAE", f"{metrics['train_mae']:.2f}")
        m4.metric("Test MAE", f"{metrics['test_mae']:.2f}")
        m5.metric("Test MSE / RMSE", f"{metrics['test_mse']:.2f} / {metrics['test_rmse']:.2f}")

        st.subheader("Test MAE by Work Mode")
        test_modes = df.loc[X_test.index, "work_mode"]
        mode_mae_rows = []
        for mode in sorted(test_modes.unique()):
            mask = test_modes == mode
            mode_mae_rows.append(
                {
                    "Work Mode": mode,
                    "Test Samples": int(mask.sum()),
                    "MAE": round(mean_absolute_error(y_test[mask], test_pred[mask]), 2),
                }
            )
        st.dataframe(pd.DataFrame(mode_mae_rows), use_container_width=True, hide_index=True)

        st.subheader("Diagnostic Plots")
        diag_left, diag_right = st.columns(2)

        with diag_left:
            fig_avp, ax_avp = plt.subplots(figsize=(7, 6))
            ax_avp.scatter(y_test, test_pred, alpha=0.75, label="Test Observations")
            min_val = float(y_test.min().iloc[0])
            max_val = float(y_test.max().iloc[0])
            ax_avp.plot([min_val, max_val], [min_val, max_val], color="red", linewidth=2, label="Ideal (y = x)")
            ax_avp.set_xlabel("Actual Productivity")
            ax_avp.set_ylabel("Predicted Productivity")
            ax_avp.set_title("Actual vs Predicted Productivity")
            ax_avp.legend()
            plt.tight_layout()
            st.pyplot(fig_avp)
            plt.close(fig_avp)

        with diag_right:
            residuals = y_test.values - test_pred
            fig_res, ax_res = plt.subplots(figsize=(7, 6))
            ax_res.scatter(test_pred, residuals, alpha=0.75, label="Residuals")
            ax_res.axhline(0, color="green", linewidth=2, label="Zero Residual")
            ax_res.set_xlabel("Predicted Productivity")
            ax_res.set_ylabel("Residuals (Actual - Predicted)")
            ax_res.set_title("Residual Plot")
            ax_res.legend()
            plt.tight_layout()
            st.pyplot(fig_res)
            plt.close(fig_res)

    # ------------------------------------------------------------------
    # Tab 4: Predicted Values Table & Interactive Predictor
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Interactive Productivity Predictor")
        p1, p2, p3 = st.columns(3)
        in_screen = p1.slider(
            "Screen Time (hours/day)",
            min_value=float(df["screen_time_hours"].min()),
            max_value=float(df["screen_time_hours"].max()),
            value=float(round(df["screen_time_hours"].mean(), 2)),
            step=0.1,
        )
        in_sleep = p2.slider(
            "Sleep Hours (hours/night)",
            min_value=float(df["sleep_hours"].min()),
            max_value=float(df["sleep_hours"].max()),
            value=float(round(df["sleep_hours"].mean(), 2)),
            step=0.1,
        )
        in_stress = p3.slider(
            "Stress Level (0–10)",
            min_value=float(df["stress_level_0_10"].min()),
            max_value=float(df["stress_level_0_10"].max()),
            value=float(round(df["stress_level_0_10"].mean(), 1)),
            step=0.1,
        )

        input_df = pd.DataFrame(
            [[in_screen, in_sleep, in_stress]], columns=MODEL_FEATURES
        )
        custom_pred = float(model.predict(input_df)[0][0])
        st.metric("Predicted Productivity (0–100)", f"{custom_pred:.2f}")

        st.divider()
        st.subheader("Test Set Actual vs. Predicted Values")
        results_df = X_test.copy()
        results_df["work_mode"] = df.loc[X_test.index, "work_mode"]
        results_df["Actual Productivity"] = y_test[TARGET_COL].values
        results_df["Predicted Productivity"] = np.round(test_pred.flatten(), 2)
        results_df["Residual (Actual - Predicted)"] = np.round(
            results_df["Actual Productivity"] - results_df["Predicted Productivity"], 2
        )
        results_df = results_df.sort_index()

        st.dataframe(results_df, use_container_width=True, height=380)

        csv_bytes = results_df.to_csv(index=True).encode("utf-8")
        st.download_button(
            label="Download Test Predictions (CSV)",
            data=csv_bytes,
            file_name="linear_regression_predictions.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()