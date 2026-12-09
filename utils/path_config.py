"""Default dataset locations relative to the repository root."""

from pathlib import Path


class PathConfig:
    """Manage default and explicitly configured dataset paths."""

    def __init__(self):
        project = Path(__file__).resolve().parents[1]
        data = project / 'data'
        self.default_config = {
            'pointcloud_root': str(data / 'RubberTree'),
            'image_root': str(data / 'multi_view_predict_outputs_images'),
            'project_root': str(project),
            'env_name': 'repository defaults',
        }
        self.current_config = self.default_config.copy()

    def get_pointcloud_root(self):
        return self.current_config['pointcloud_root']

    def get_image_root(self):
        return self.current_config['image_root']

    def get_project_root(self):
        return self.current_config['project_root']

    def get_all_paths(self):
        return self.get_pointcloud_root(), self.get_image_root(), self.get_project_root()

    def verify_paths(self):
        results = {
            'pointcloud': Path(self.get_pointcloud_root()).is_dir(),
            'image': Path(self.get_image_root()).is_dir(),
            'project': Path(self.get_project_root()).is_dir(),
        }
        return all(results.values()), results

    def print_config(self):
        print(f"Environment: {self.current_config['env_name']}")
        print(f"Project root: {self.get_project_root()}")
        print(f"Point cloud root: {self.get_pointcloud_root()}")
        print(f"Image root: {self.get_image_root()}")
        all_ok, results = self.verify_paths()
        for name, exists in results.items():
            print(f"  {name}: {'OK' if exists else 'Missing'}")
        return all_ok

    def set_custom_paths(self, pointcloud_root=None, image_root=None, project_root=None):
        self.current_config = {
            'pointcloud_root': pointcloud_root or self.default_config['pointcloud_root'],
            'image_root': image_root or self.default_config['image_root'],
            'project_root': project_root or self.default_config['project_root'],
            'env_name': 'custom',
        }


path_config = PathConfig()


def get_data_paths():
    return path_config.get_pointcloud_root(), path_config.get_image_root()


def get_pointcloud_root():
    return path_config.get_pointcloud_root()


def get_image_root():
    return path_config.get_image_root()


def verify_data_paths():
    return path_config.verify_paths()


def print_path_config():
    return path_config.print_config()
