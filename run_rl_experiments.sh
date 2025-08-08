#!/bin/bash

# This script runs a suite of reinforcement learning experiments to compare
# different network architectures and configurations. It provides a turnkey
# way to generate all the data needed for the final analysis.

# Define the environments and network configurations to test.
ENVS=("CartPole-v1" "Acrobot-v1" "MountainCar-v0" "ALE/Pong-v5")
CONFIGS=(
    "mlp"
    "hrm_stateless"
    "hrm_stateful"
    "hybrid_hrm_mlp_stateful"
)

# Keep track of failed experiments
FAILED_EXPERIMENTS=()

# Loop over each environment and configuration.
for env_id in "${ENVS[@]}"; do
    for config in "${CONFIGS[@]}"; do

        # Sanitize env_id for use in directory names and config selection
        env_name=$(echo "$env_id" | tr '/' '_')

        echo "======================================================================"
        echo "Starting Experiment"
        echo "  - Environment: $env_id"
        echo "  - Configuration: $config"
        echo "======================================================================"

        # Base command
        CMD="python rl/experiments/run_experiment.py agent=ppo env=$env_name"

        # Append network-specific configurations
        case $config in
            "mlp")
                CMD="$CMD network=mlp"
                ;;
            "hrm_stateless")
                CMD="$CMD network=hrm ++network.stateful=false"
                ;;
            "hrm_stateful")
                CMD="$CMD network=hrm ++network.stateful=true"
                ;;
            "hybrid_hrm_mlp_stateful")
                CMD="$CMD network=hrm_actor_mlp_critic ++network.actor.stateful=true"
                ;;
            *)
                echo "ERROR: Unknown configuration: $config"
                FAILED_EXPERIMENTS+=("$env_id | $config")
                continue
                ;;
        esac

        output_dir="outputs/turnkey/${env_name}/${config}"
        CMD="$CMD hydra.run.dir=$output_dir"

        echo "Executing command:"
        echo "  $CMD"
        echo "----------------------------------------------------------------------"

        # Execute the command and capture the exit code.
        eval $CMD
        EXIT_CODE=$?

        echo "----------------------------------------------------------------------"
        if [ $EXIT_CODE -ne 0 ]; then
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "WARNING: Experiment FAILED with exit code $EXIT_CODE"
            echo "  - Environment: $env_id"
            echo "  - Configuration: $config"
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            FAILED_EXPERIMENTS+=("$env_id | $config")
        else
            echo "Finished Experiment Successfully"
            echo "  - Environment: $env_id"
            echo "  - Configuration: $config"
        fi
        echo "======================================================================"
        echo ""

    done
done

echo "######################################################################"
echo "All experiments finished."
echo "######################################################################"
echo ""

if [ ${#FAILED_EXPERIMENTS[@]} -ne 0 ]; then
    echo "The following experiments failed:"
    for failure in "${FAILED_EXPERIMENTS[@]}"; do
        echo "  - $failure"
    done
    echo ""
fi

echo "You can now generate the comparison report by running:"
echo "python rl/reports/compare_runs.py \"outputs/turnkey/*/*\""
