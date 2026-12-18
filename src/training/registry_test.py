"""Can we write to and read from the Hopsworks Model Registry from this machine?"""
import json
import os
import tempfile

from src.utils.hops import get_fs

project, _ = get_fs()
mr = project.get_model_registry()

with tempfile.TemporaryDirectory() as d:
    with open(os.path.join(d, "hello.json"), "w") as f:
        json.dump({"note": "registry connectivity test"}, f)
    model = mr.python.create_model("registry_test", metrics={"rmse": 1.0},
                                   description="connectivity test")
    model.save(d)
print("saved:", model.name, "version", model.version)

m = mr.get_model("registry_test", version=model.version)
print("read back:", m.name, m.version, getattr(m, "training_metrics", None))
m.delete()
print("deleted the test model")