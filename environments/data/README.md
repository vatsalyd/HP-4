# Source-preparation environment

Use the existing SSH Python executable for the current P1-01/P1-02 preparation stage:

```text
/home/iitm150/HP-4/notebooks/.venv/bin/python
```

Requirements: Python 3.10+ and PyArrow. This stage uses standard-library PCM WAV inspection and never imports a model or downloads data. No additional installation or change to the shared baseline environment is required if its existing PyArrow import works.

The recovered SSH package inventory recorded Python 3.11.17 and PyArrow 17.0.0. Local software tests used Windows Python 3.14.8 and PyArrow 25.0.1. Those are observed environments, not a newly validated Linux dependency lock. Run the component tests on SSH before full extraction; the tool records its actual Python/platform/hostname/PyArrow version and relevant code hashes for compatible resume.

This does not prepare the future DeepFilterNet or IndicConformer environments. Select eligible public pre-PS checkpoints, pin/test their actual dependencies separately after native development labels are ready, and compare original/denoised versions of the 100 calibration clips before full processing. Keep the other 100 audit clips sealed during selection. The source-extraction environment and code remain unchanged. See the [SSH runbook](../../docs/Part_1_Data_Preparation_SSH.md).
