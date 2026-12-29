"""
Doit build file for CDS Returns pipeline.
"""

import os
import platform
import sys
from pathlib import Path

import chartbook
from doit.tools import run_once

sys.path.insert(1, "./src/")

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
OUTPUT_DIR = BASE_DIR / "_output"
DATAFRAME_DOCS = sorted(Path("docs_src/dataframes").glob("*.md"))
OS_TYPE = "nix" if platform.system() != "Windows" else "windows"

# A download that fails stops only the tasks that need it.
DOIT_CONFIG = {"continue": True}



## Helpers for handling Jupyter Notebook tasks
os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"


# fmt: off
def jupyter_execute_notebook(notebook_path):
    return f"jupyter nbconvert --execute --to notebook --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return f"jupyter nbconvert --to html --output-dir={output_dir} {notebook_path}"
# fmt: on


def mv(from_path, to_path):
    from_path = Path(from_path)
    to_path = Path(to_path)
    to_path.mkdir(parents=True, exist_ok=True)
    if OS_TYPE == "nix":
        command = f"mv {from_path} {to_path}"
    else:
        command = f"move {from_path} {to_path}"
    return command


def task_config():
    """Create directories for data and output."""
    def create_dirs():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "actions": [create_dirs],
        "targets": [DATA_DIR, OUTPUT_DIR],
        # doit cannot fingerprint a folder, so without this the task would run every time.
        "uptodate": [run_once],
        "verbosity": 2,
    }


def task_pull_fred():
    """Pull Treasury yields from FRED (public)."""
    return {
        "actions": ["python src/pull_fred.py"],
        "file_dep": ["src/pull_fred.py"],
        "targets": [DATA_DIR / "fred.parquet"],
        "verbosity": 2,
        "task_dep": ["config"],
    }


def task_pull_fed_yield_curve():
    """Pull the zero-coupon yield curve of the Federal Reserve (public)."""
    return {
        "actions": ["python src/pull_fed_yield_curve.py"],
        "file_dep": ["src/pull_fed_yield_curve.py"],
        "targets": [DATA_DIR / "fed_yield_curve.parquet"],
        "verbosity": 2,
        "task_dep": ["config"],
    }


def task_pull_wrds_cds():
    """Pull Markit CDS data from WRDS (WRDS login)."""
    return {
        "actions": ["python src/pull_markit_cds.py"],
        "file_dep": ["src/pull_markit_cds.py"],
        "targets": [
            DATA_DIR / "markit_cds.parquet",
            DATA_DIR / "markit_red_crsp_link.parquet",
            DATA_DIR / "markit_credit_events.parquet",
            DATA_DIR / "markit_cds_subsetted_to_crsp.parquet",
        ],
        "verbosity": 2,
        "task_dep": ["config"],
    }


def task_pull_hkm():
    """Pull the files of He, Kelly and Manela from Manela's website (public), for the comparison with their results."""
    return {
        "actions": ["python src/pull_he_kelly_manela.py"],
        "file_dep": ["src/pull_he_kelly_manela.py"],
        "targets": [
            DATA_DIR / "He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv",
            DATA_DIR / "He_Kelly_Manela_Factors_And_Test_Assets.csv",
        ],
        "verbosity": 2,
        "task_dep": ["config"],
    }


def task_calc():
    """Calculate monthly CDS contract and portfolio returns."""
    return {
        "actions": ["python src/calc_cds_returns.py"],
        "file_dep": [
            "src/calc_cds_returns.py",
            DATA_DIR / "markit_cds.parquet",
            DATA_DIR / "markit_credit_events.parquet",
            DATA_DIR / "fed_yield_curve.parquet",
            DATA_DIR / "fred.parquet",
        ],
        "targets": [
            DATA_DIR / "markit_cds_returns.parquet",
            DATA_DIR / "markit_cds_contract_returns.parquet",
            DATA_DIR / "markit_cds_spread_portfolios.parquet",
            DATA_DIR / "replication_palhares.parquet",
        ],
        "verbosity": 2,
        "task_dep": ["pull_fred", "pull_fed_yield_curve", "pull_wrds_cds"],
    }


def task_replicate_hkm():
    """Replicate the 20 CDS portfolios of He, Kelly and Manela."""
    return {
        "actions": ["python src/replicate_hkm.py"],
        "file_dep": [
            "src/replicate_hkm.py",
            "src/calc_cds_returns.py",
            DATA_DIR / "markit_cds.parquet",
            DATA_DIR / "markit_red_crsp_link.parquet",
            DATA_DIR / "fed_yield_curve.parquet",
            DATA_DIR / "fred.parquet",
        ],
        "targets": [
            DATA_DIR / "replication_hkm.parquet",
            DATA_DIR / "hkm_portfolios_all_quotes.parquet",
        ],
        "verbosity": 2,
        "task_dep": ["pull_fred", "pull_fed_yield_curve", "pull_wrds_cds"],
    }


def task_format():
    """Create FTSFR standardized datasets."""
    return {
        "actions": ["python src/create_ftsfr_datasets.py"],
        "file_dep": [
            "src/create_ftsfr_datasets.py",
            DATA_DIR / "markit_cds_returns.parquet",
            DATA_DIR / "markit_cds_contract_returns.parquet",
            DATA_DIR / "markit_cds_spread_portfolios.parquet",
            DATA_DIR / "replication_palhares.parquet",
            DATA_DIR / "replication_hkm.parquet",
        ],
        "targets": [
            DATA_DIR / "ftsfr_cds_portfolio_returns.parquet",
            DATA_DIR / "ftsfr_cds_contract_returns.parquet",
            DATA_DIR / "cds_portfolio_returns.parquet",
        ],
        "verbosity": 2,
        "task_dep": ["calc", "replicate_hkm"],
    }


def task_compare_to_papers():
    """Write our numbers next to the published ones."""
    return {
        "actions": ["python src/compare_to_papers.py"],
        "file_dep": [
            "src/compare_to_papers.py",
            DATA_DIR / "cds_portfolio_returns.parquet",
            DATA_DIR / "hkm_portfolios_all_quotes.parquet",
            DATA_DIR / "He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv",
            DATA_DIR / "He_Kelly_Manela_Factors_And_Test_Assets.csv",
        ],
        "targets": [
            OUTPUT_DIR / "palhares_table1.csv",
            OUTPUT_DIR / "palhares_long_short.csv",
            OUTPUT_DIR / "hkm_posted_comparison.csv",
            OUTPUT_DIR / "hkm_tables_4_and_5.csv",
        ],
        "verbosity": 2,
        "task_dep": ["format", "replicate_hkm", "pull_hkm"],
    }


def task_check_spread_limit():
    """Compare spread limits for the portfolios with the table of Palhares."""
    return {
        "actions": ["python src/check_spread_limit.py"],
        "file_dep": [
            "src/check_spread_limit.py",
            "src/calc_cds_returns.py",
            "src/compare_to_papers.py",
            DATA_DIR / "markit_cds.parquet",
            DATA_DIR / "markit_credit_events.parquet",
            DATA_DIR / "markit_red_crsp_link.parquet",
            DATA_DIR / "He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv",
            DATA_DIR / "He_Kelly_Manela_Factors_And_Test_Assets.csv",
        ],
        "targets": [OUTPUT_DIR / "spread_limits.csv"],
        "verbosity": 2,
        "task_dep": ["pull_fred", "pull_fed_yield_curve", "pull_wrds_cds", "pull_hkm"],
    }


def task_test():
    """Check the input data, the code and the finished datasets."""
    return {
        "actions": ["python -m pytest -q"],
        "file_dep": [
            *sorted(Path("src").glob("*.py")),
            *sorted(Path("tests").glob("*.py")),
            "chartbook.toml",
            "dodo.py",
            *DATAFRAME_DOCS,
            DATA_DIR / "markit_cds.parquet",
            DATA_DIR / "ftsfr_cds_portfolio_returns.parquet",
            DATA_DIR / "ftsfr_cds_contract_returns.parquet",
            DATA_DIR / "cds_portfolio_returns.parquet",
        ],
        "verbosity": 2,
        "task_dep": ["compare_to_papers", "check_spread_limit"],
    }


notebook_tasks = {
    "summary_cds_returns_ipynb": {
        "path": "./src/summary_cds_returns_ipynb.py",
        "file_dep": [
            DATA_DIR / "ftsfr_cds_portfolio_returns.parquet",
            DATA_DIR / "ftsfr_cds_contract_returns.parquet",
            OUTPUT_DIR / "palhares_table1.csv",
            OUTPUT_DIR / "hkm_tables_4_and_5.csv",
        ],
        "targets": [],
    },
}
notebook_files = []
for notebook in notebook_tasks.keys():
    pyfile_path = Path(notebook_tasks[notebook]["path"])
    notebook_files.append(pyfile_path)


def task_run_notebooks():
    """Execute summary notebook and convert to HTML."""
    for notebook in notebook_tasks.keys():
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix(".ipynb")
        yield {
            "name": notebook,
            "actions": [
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                OUTPUT_DIR / f"{notebook}.html",
                *notebook_tasks[notebook]["targets"],
            ],
            "clean": True,
            "task_dep": ["compare_to_papers"],
        }


def task_generate_charts():
    """Generate interactive HTML charts."""
    return {
        "actions": ["python src/generate_chart.py"],
        "file_dep": [
            "src/generate_chart.py",
            DATA_DIR / "ftsfr_cds_portfolio_returns.parquet",
        ],
        "targets": [
            OUTPUT_DIR / "cds_returns_replication.html",
            OUTPUT_DIR / "cds_cumulative_returns.html",
        ],
        "verbosity": 2,
        "task_dep": ["format"],
    }


def task_generate_pipeline_site():
    """Generate chartbook documentation site."""
    return {
        "actions": ["chartbook docs build -f"],
        "file_dep": [
            "chartbook.toml",
            "docs_src/replication_notes.md",
            *DATAFRAME_DOCS,
            *notebook_files,
            OUTPUT_DIR / "cds_returns_replication.html",
            OUTPUT_DIR / "cds_cumulative_returns.html",
        ],
        "targets": [BASE_DIR / "docs" / "index.html"],
        "verbosity": 2,
        "task_dep": ["run_notebooks", "generate_charts"],
    }
