# References and external dependencies

The control combination and adapters in this repository are an independent implementation. References to papers describe their role in the design and do not claim author-provided code or exact benchmark reproduction.

- **PSS:** [Principal Steering Subspaces](https://arxiv.org/abs/2609.33765) motivates forward-response probing and low-dimensional noise control.
- **Activation control:** [CTRL-STEER](https://arxiv.org/abs/2606.00269) motivates selected FFN coefficient interventions and feedback regulation. The LQR/lookahead hybrid is an independent extension.
- **Published neuron cluster:** `UP_CLUSTER` in `openvla_repro/activation_steering.py` uses the `up_10` list from [mechanistic-steering-vlas](https://github.com/Physical-AI-Safety-Institute/mechanistic-steering-vlas/blob/main/openvla/libero_experiments/configs/interventions/dictionaries.yaml), Git blob `c22c639a8cb7be64c7260914a4fa199744d33727`. The original selection procedure is not reproduced.
- **RoboMimic runtime:** [DSRL](https://github.com/ajwagen/dsrl), pinned to `8d21b9cf55459f022c0e769bca1343edd9d30e5a`, including its DPPO and customized Stable-Baselines3 dependencies. These upstream sources are downloaded separately under their own licenses.
- **OpenVLA runtime:** [OpenVLA](https://github.com/openvla/openvla), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and the explicitly selected checkpoint provide the external model/simulator environment and retain their respective terms.
- **Numerical implementation:** PyTorch provides activation hooks; NumPy and SciPy provide linear algebra and `scipy.linalg.solve_discrete_are`.
- **Optional joint experiments:** [MadhumithaThota/vla-activation-steering](https://github.com/MadhumithaThota/vla-activation-steering/tree/52301eb27e36244530c67cf7e3662b4b4b76707c) supplies the `steering` package. We use its adaptive SVD, point robot, policies, simulator sampling, query accounting, reference planners and experiment metrics. See [the integration notes](docs/paired-steering.md) for the division of work and the pinned installation.

No upstream model weights, datasets or vendored upstream source trees are included in this repository.
