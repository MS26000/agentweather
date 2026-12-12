"""Hopsworks connection helper."""
import os

import hopsworks
from dotenv import load_dotenv

load_dotenv()


def get_fs():
    project = hopsworks.login(
        host=os.getenv("HOPSWORKS_HOST"),
        project=os.getenv("HOPSWORKS_PROJECT"),
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
    )
    return project, project.get_feature_store()