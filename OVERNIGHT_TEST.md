# Overnight Ray Tune Test - Configuration & Monitoring

## Test Purpose
Validate Ray Tune infrastructure overnight with reduced search space:
- Check for exceptions or crashes
- Monitor GPU temperature and utilization
- Verify ASHA scheduler and early stopping work correctly
- Validate Optuna Bayesian optimization

## Configuration Summary

### Search Space (Reduced)
- `num_layers`: [3, 4, 5, 6] (4 choices)
- `neurons_per_layer`: [64, 128, 512, 1024, 2048] (5 choices)
- **Total combinations**: 4 × 5 = 20 discrete configs

### ASHA Scheduler (Relaxed)
- `max_t`: 1000 epochs (very high safety limit)
- `grace_period`: 100 epochs (allow long learning phase)
- `reduction_factor`: 2 (prune worst 1/2, less aggressive)
- **ASHA rungs**: 100, 200, 400, 800 epochs

### Search Configuration
- `num_samples`: 10 trials (validation run)
- `search_alg`: "optuna" (Bayesian optimization enabled)
- **Parallel trials**: 2 (1 GPU per trial)

### Early Stopping (Individual Trial)
- `patience`: 20 epochs (from config.py)
- `min_delta`: 0.0001 mm
- `restore_best`: True

## Expected Behavior

### Timeline Estimates (2 GPUs parallel)
- **Fast configs** (small networks, early convergence): 30-50 epochs → ~10 min/trial
- **Good configs** (converge at 100-200 epochs): ~25-45 min/trial  
- **Average**: ~30 min/trial → 5 hours for 10 trials (sequential)
- **With 2 parallel**: ~2.5-3 hours effective (plus ASHA overhead)

### ASHA Pruning Strategy
1. **Before 100 epochs**: No ASHA pruning (grace period)
2. **At 100 epochs**: Prune worst 50% (keep 5 trials)
3. **At 200 epochs**: Prune worst 50% of remaining (keep 2-3 trials)
4. **At 400+ epochs**: Best 1-2 trials continue if still improving

### Early Stopping (Patience)
- Stops trials that plateau for 20 epochs (no improvement ≥ 0.0001mm)
- Works independently of ASHA (handles individual convergence)
- Most trials expected to stop at 50-200 epochs via patience

## Hardware Monitoring

### GPU Temperature Thresholds
- **Normal operation**: 60-80°C
- **Warning zone**: 80-85°C (acceptable under load)
- **Concern zone**: 85-90°C (sustained - check cooling)
- **Critical**: >90°C (thermal throttling likely)

### GPU Utilization
- **Expected**: 90-100% during training
- **Low utilization** (<50%): Possible bottleneck (data loading, CPU preprocessing)

### GPU Memory
- **Expected per trial**: 
  - Small models (64-128 neurons): ~2-4 GB
  - Large models (1024-2048 neurons): ~8-12 GB
- **Monitor**: Memory should be stable, not growing over time

### Monitoring via TensorBoard
Each trial logs to: `~/benoist_rabbit_killer/ray_tune/ndi_tune_TIMESTAMP/trial_ID/`

Metrics logged per epoch:
- `hardware/gpu0_temperature_C`
- `hardware/gpu0_utilization_%`
- `hardware/gpu0_memory_used_MB`
- `hardware/gpu1_temperature_C` (if 2nd GPU used)
- `hardware/gpu1_utilization_%`
- `hardware/gpu1_memory_used_MB`

## How to Run

### Start the overnight test:
```bash
# Activate environment
conda activate RabbitKiller

# Launch Ray Tune (will run 10 trials with 2 parallel)
cd d:\_Sources\NDI_bias_correction
python -m ndi_bias_correction tune

# Alternative: Override samples for longer test
python -m ndi_bias_correction tune --num-samples 20
```

### Monitor during run:
```bash
# Check Ray Dashboard (if configured)
# Default: http://localhost:8265

# Check trial outputs (Linux)
tail -f ~/benoist_rabbit_killer/ray_tune/ndi_tune_*/trial_*/output.log

# Check GPU temperature directly (Linux)
watch -n 1 nvidia-smi

# Launch TensorBoard for specific trial (after some epochs)
tensorboard --logdir ~/benoist_rabbit_killer/ray_tune/ndi_tune_TIMESTAMP/trial_00000/
```

## What to Check in the Morning

### 1. Process Status
- [ ] Did Ray Tune complete successfully?
- [ ] Any Python exceptions in output?
- [ ] How many trials completed vs stopped early?

### 2. Hardware Health
- [ ] Peak GPU temperatures (check TensorBoard hardware metrics)
- [ ] Any thermal throttling warnings in nvidia-smi logs?
- [ ] GPU memory stable (no leaks)?

### 3. ASHA Performance
- [ ] How many trials reached 100 epochs? (should be ~all 10)
- [ ] How many trials reached 200 epochs? (ASHA should prune ~50%)
- [ ] Did best trials continue to 300+ epochs?

### 4. Early Stopping
- [ ] Did patience-based early stopping trigger? (should see "No improvement for 20 epochs")
- [ ] Average epochs per trial (expect 50-200 range)

### 5. Optuna Learning
- [ ] Do later trials show better initial performance? (Optuna learning)
- [ ] Best val_loss_p95 across all trials?
- [ ] Which config performed best? (check `best_trial.pkl` or Ray Tune output)

## Troubleshooting

### If temperatures too high (>90°C sustained):
- Reduce to 1 parallel trial: Edit `tune_config.py` → `RESOURCES_PER_TRIAL = {"cpu": 4, "gpu": 1}`
- This effectively serializes trials (1 at a time) to reduce thermal load

### If trials running too long:
- Decrease patience: Add to `SEARCH_SPACE`: `"early_stopping_patience": tune.choice([10, 15])`
- Or decrease max_t: Edit `SCHEDULER_CONFIG` → `"max_t": 500`

### If not enough trials complete overnight:
- Most trials should stop via patience (20 epochs no improvement)
- If not, network may need more epochs to converge
- Consider: Increase grace_period to 150 epochs for next run

## Next Steps After Validation

### If Validation Successful (Tonight → Weekend):

1. **Update tune_config.py for weekend run**:
   ```python
   # Change in SEARCH_CONFIG:
   "num_samples": 10,  # ← Change to 30-50
   ```
   
2. **Launch weekend tuning** (Friday evening):
   ```bash
   conda activate RabbitKiller
   cd d:\_Sources\NDI_bias_correction
   python -m ndi_bias_correction tune  # Will run 30-50 trials over weekend
   ```

3. **Monday analysis** (see RAY_TUNE_ANALYSIS.md):
   - Run quick analysis script to get top 5 trials
   - Generate quality vs speed scatter plot
   - Analyze parameter impact on convergence
   - Extract best hyperparameters for production

4. **Production training** (Monday/Tuesday):
   ```bash
   # Use best hyperparameters from weekend tuning
   python -m ndi_bias_correction train --epochs 1000
   ```

### If Issues Found:

1. **Hardware problems** (temps >90°C sustained):
   - Reduce to 1 parallel trial (serialize): Edit `RESOURCES_PER_TRIAL = {"gpu": 1}`
   
2. **Trials too short** (all stopping at 100-150 epochs before converging):
   - Increase patience: Add to SEARCH_SPACE: `"early_stopping_patience": tune.choice([30, 40])`
   
3. **Trials too long** (many hitting 800+ epochs):
   - More aggressive ASHA: Change `reduction_factor: 2` → `3`

---
**Created**: November 6, 2025
**Test Start**: [Fill in when you launch]
**Test Complete**: [Fill in next morning]
**Status**: [Success / Issues found - document below]

## Validation Notes (Fill in tomorrow)

### Hardware:
- Peak GPU0 temperature: ___°C
- Peak GPU1 temperature: ___°C
- Any thermal throttling? Y/N

### Performance:
- Trials completed: ___ / 10
- Average epochs per trial: ___
- Total time: ___ hours
- Any crashes/exceptions? Y/N

### ASHA Behavior:
- Trials reaching 100 epochs: ___
- Trials reaching 200 epochs: ___
- Trials reaching 400 epochs: ___

### Best Result:
- Best val_loss_p95: ___ mm
- Best trial hyperparameters: 
  - num_layers: ___
  - neurons_per_layer: ___

### Ready for weekend? Y/N
If yes, update num_samples to 30-50 in tune_config.py
