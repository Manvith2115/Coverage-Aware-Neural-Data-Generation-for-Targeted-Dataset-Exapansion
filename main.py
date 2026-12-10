
import subprocess
import sys
from pathlib import Path


def run_step(description, module):

    print("\n" + "=" * 60)
    print(description)
    print("=" * 60)

    subprocess.run(
        [sys.executable, "-m", module],
        cwd=PROJECT_ROOT,
        check=True
    )


PROJECT_ROOT = Path(__file__).resolve().parent


def main():

    steps = [
        (
            "STEP 1: Generate synthetic datasets",
            "experiments.create_synthetic_dataset"
        ),
        (
            "STEP 2: Evaluate initial coverage gap",
            "experiments.evaluate_coverage_gap"
        ),
        (
            "STEP 3: Train Conditional VAE",
            "experiments.train_cvae"
        ),
        (
            "STEP 4: Filter generated samples",
            "experiments.filter_generated"
        ),
        (
            "STEP 5: Evaluate augmentation",
            "experiments.evaluate_augmentation"
        )
    ]

    print("COVERAGE-AWARE DATA GENERATION PIPELINE")

    try:

        for description, module in steps:
            run_step(description, module)

        print("\n" + "=" * 60)
        print("COMPLETE PIPELINE EXECUTED SUCCESSFULLY")
        print("=" * 60)

    except subprocess.CalledProcessError as error:

        print("\nPipeline stopped because a step failed.")
        print("Failed module:", error.cmd[-1])
        sys.exit(error.returncode)


if __name__ == "__main__":
    main()
