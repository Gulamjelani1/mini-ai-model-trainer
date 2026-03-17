from abc import ABC, abstractmethod

# ModelConfig
class ModelConfig:
    def __init__(self, name, lr, epochs):
        self.model_name = name
        self.learning_rate = lr
        self.epochs = epochs

    def __repr__(self):
        return f"{self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# BaseModel
class BaseModel(ABC):
    model_count = 0  # Class Attribute

    def __init__(self, config):
        self.config = config  # Composition
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data):
        pass

    @abstractmethod
    def evaluate(self, data):
        pass


# LinearRegressionModel
class LinearRegressionModel(BaseModel):

    def __init__(self, learning_rate=0.01, epochs=10):
        config = ModelConfig("LinearRegression", learning_rate, epochs)
        super().__init__(config)

    def train(self, data):
        print("LinearRegression: Training")

    def evaluate(self, data):
        print("LinearRegression: Evaluating")


# NeuralNetworkModel
class NeuralNetworkModel(BaseModel):

    def __init__(self, layers, learning_rate=0.01, epochs=10):
        config = ModelConfig("NeuralNetwork", learning_rate, epochs)
        super().__init__(config)
        self.layers = layers

    def train(self, data):
        print("NeuralNetwork: Training")

    def evaluate(self, data):
        print("NeuralNetwork: Evaluating")


# DataLoader
class DataLoader:
    def __init__(self, dataset):
        self.dataset = dataset

    def get_data(self):
        return self.dataset


# Trainer
class Trainer:
    def __init__(self, model, loader):
        self.model = model  # Aggregation
        self.loader = loader

    def run(self):
        data = self.loader.get_data()
        self.model.train(data)
        self.model.evaluate(data)


# Main
if __name__ == "__main__":
    data = [1, 2, 3, 4, 5]

    loader = DataLoader(data)

    model = LinearRegressionModel()
    trainer = Trainer(model, loader)
    trainer.run()