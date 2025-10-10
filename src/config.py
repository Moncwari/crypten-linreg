import os
from pathlib import Path

class Config:
    # Логирование
    LOGLEVEL = os.getenv("LOGLEVEL", "DEBUG")

    # Пути к данным
    X_TRAIN_PATH = Path(os.getenv("X_TRAIN_PATH", "/data/homework/x_train_norm_worker1.pth"))
    X_TEST_PATH = Path(os.getenv("X_TEST_PATH", "/data/homework/x_test_norm_worker1.pth"))
    Y_TRAIN_PATH = Path(os.getenv("Y_TRAIN_PATH", "/data/homework/y_train_worker1.pth"))
    Y_TEST_PATH = Path(os.getenv("Y_TEST_PATH", "/data/homework/y_test_worker1.pth"))

    # Параметры вычислений
    PRECISION = int(os.getenv("PRECISION", "16"))
    EPOCHS = int(os.getenv("EPOCHS", "20"))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", "512"))

    def _validate_numeric_params(self):
        """Валидация числовых параметров."""
        if self.PRECISION <= 0:
            raise ValueError("PRECISION must be positive")
        if self.EPOCHS <= 0:
            raise ValueError("EPOCHS must be positive")
        if self.BATCH_SIZE <= 0:
            raise ValueError("BATCH_SIZE must be positive")

    @staticmethod
    def validate_paths():
        """Статический метод для валидации путей перед использованием."""
        config = Config()
        for attr, path in [
            ("X_TRAIN_PATH", config.X_TRAIN_PATH),
            ("X_TEST_PATH", config.X_TEST_PATH),
            ("Y_TRAIN_PATH", config.Y_TRAIN_PATH),
            ("Y_TEST_PATH", config.Y_TEST_PATH),
        ]:
            if not path.exists():
                raise FileNotFoundError(f"Path for {attr} does not exist: {path}")

# Создание экземпляра конфигурации
config = Config()