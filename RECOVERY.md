# NFL Research Lab recovery index

This public branch contains general evaluation methods and generated controls. The NFL Big Data Bowl study continues on an authorized private research branch stored in a Git bundle. Authorized project owners can restore the research commit with the bundle in the private Kaggle version. The archive checksum, exact private commit and six input fingerprints are recorded in its version and sent in the PI review.

- Verify the ZIP checksum and run `git bundle verify`.
- Clone independently with `git clone -b research/v2-opid v21-research.bundle recovery`, then match the HEAD to the private version's manifest.
- Locate official inputs through the competition mount and verify them against the private snapshot before analysis.
- Run the public generated controls with `python -m experiments.v21_synthetic --out synthetic.json`. They require NumPy and scikit-learn.

The development design fixes a task endpoint before fitting, groups outer folds by athlete, fits scaling on training folds, and compares nested models on identical held-out examples. Recorded termination and unknown truncation have distinct effects on a deadline endpoint. The public controls exercise timestamp anchoring, task-specific signal, and truncation with known truth.

[Competition data](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) · [Competition rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/rules)

## V2.1 stage status

The anchor audit, observed deadline endpoint and paired transfer experiment are ready for PI review. This branch carries the generic evaluator and simulation fixtures. The official-input replay, competition-specific analysis, figures, scientific decisions and independent bundle verification are available to the authorized owner in the private V2.1 Kaggle notebook.

[Private owner recovery entry](https://www.kaggle.com/code/richedookyu/nfl-research-lab-v2-1-opid-20261130)

## V2.2 owner recovery

The compositional motion, conditional trajectory and observation-budget experiments have reached PI review. Public artifacts are reusable data-independent algorithms and synthetic tests. The private checkpoint has the exact commit, archive checksum, input-fingerprint check and reproduction outputs.

[Private V2.2 owner recovery](https://www.kaggle.com/code/richedookyu/nfl-research-lab-v2-2-opid-20261130)

## V2.5 public methods

The data-independent two-task Gaussian code is in `src/dynamics/task_gaussian.py`. It implements exact game-route cell collapse, common-game covariance, and Cholesky conditioning. Run the algebra tests with `python -m unittest discover -s tests -p 'test_v25*.py' -v`. Research fits, player-level inputs, and replay states are maintained under authorized private access.

## V3 public route-clock methods

The data-independent native-time speed and competing-event utilities are in `src/dynamics/route_clock.py`. Verify them with `python -m unittest discover -s tests -p 'test_v3_clock.py' -v`. This branch contains the operator and algebra tests. Experiment inputs, per-route forecasts and fitted state require authorized private recovery.
