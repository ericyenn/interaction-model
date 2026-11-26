# Documentation map

- [How it works](how-it-works.md): the model's input stream, its five actions, how a decision is made, and how the app
  runs lookups and replies. Start here.
- [Training and evaluation](training.md): checkpoints, the v3 data pipeline step by step, and results.
- [Input contract v2](input-contract-v2.md): the sampling clock and stream rules (v3 only changed the actions and tool
  events). The code is authoritative.
- [Serving on Modal](../serving/README.md): merge a Tinker checkpoint and serve it with SGLang.
- [history/](history/): design specs, implementation plans and reports from each stage (v1 playground → one-box
  trained model → v3 delegate/skip/respond → v3b replies → live app → Modal). They describe the project as it was
  when written; they are background, not current instructions.
