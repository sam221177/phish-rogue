"""
Neural Network Models (PyTorch)

Implements a PyTorch MLP classifier for phishing detection.
This is our extension to provide a modern deep learning baseline.
"""

from typing import Tuple, Optional, List
import warnings

import numpy as np

from src.config import PYTORCH_MLP_CONFIG, RANDOM_SEED

# PyTorch imports (optional)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn(
        "PyTorch not installed. Install with: pip install torch",
        ImportWarning
    )


class MLPNetwork(nn.Module):
    """
    Multi-Layer Perceptron neural network for binary classification.
    
    Architecture:
    - Input layer (n_features)
    - Hidden layers with ReLU activation
    - Dropout for regularization
    - Output layer (2 classes for classification)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, ...] = (64, 32),
        dropout_rate: float = 0.2
    ):
        """
        Initialize the MLP network.
        
        Args:
            input_dim: Number of input features
            hidden_dims: Tuple of hidden layer sizes
            dropout_rate: Dropout probability for regularization
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ])
            prev_dim = hidden_dim
        
        # Output layer (2 classes)
        layers.append(nn.Linear(prev_dim, 2))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(x)


class TorchMLPClassifier:
    """
    Scikit-learn compatible wrapper for PyTorch MLP classifier.
    
    Provides fit/predict/predict_proba interface compatible with sklearn.
    
    Example:
        >>> clf = TorchMLPClassifier(input_dim=30)
        >>> clf.fit(X_train, y_train)
        >>> predictions = clf.predict(X_test)
        >>> probabilities = clf.predict_proba(X_test)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, ...] = None,
        dropout_rate: float = None,
        learning_rate: float = None,
        batch_size: int = None,
        max_epochs: int = None,
        early_stopping_patience: int = None,
        random_state: int = None,
        device: Optional[str] = None
    ):
        """
        Initialize the MLP classifier.
        
        Args:
            input_dim: Number of input features
            hidden_dims: Tuple of hidden layer sizes
            dropout_rate: Dropout probability
            learning_rate: Learning rate for Adam optimizer
            batch_size: Mini-batch size for training
            max_epochs: Maximum number of training epochs
            early_stopping_patience: Epochs to wait for improvement before stopping
            random_state: Random seed for reproducibility
            device: Device to use ('cuda', 'mps', or 'cpu')
        """
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is not installed. Install with: pip install torch"
            )
        
        # Use defaults from config if not specified
        config = PYTORCH_MLP_CONFIG.copy()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or config["hidden_dims"]
        self.dropout_rate = dropout_rate or config["dropout_rate"]
        self.learning_rate = learning_rate or config["learning_rate"]
        self.batch_size = batch_size or config["batch_size"]
        self.max_epochs = max_epochs or config["max_epochs"]
        self.early_stopping_patience = early_stopping_patience or config["early_stopping_patience"]
        self.random_state = random_state or RANDOM_SEED
        
        # Determine device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        # Set random seed
        torch.manual_seed(self.random_state)
        if self.device == "cuda":
            torch.cuda.manual_seed(self.random_state)
        
        # Initialize model
        self._build_model()
        
        # Training history
        self.history_ = {"train_loss": [], "val_loss": []}
    
    def _build_model(self):
        """Build the neural network model."""
        self.model = MLPNetwork(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            dropout_rate=self.dropout_rate
        ).to(self.device)
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = False
    ) -> "TorchMLPClassifier":
        """
        Fit the model to training data.
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features (optional, for early stopping)
            y_val: Validation labels (optional, for early stopping)
            verbose: Whether to print training progress
            
        Returns:
            self
        """
        # Convert to tensors
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        # Create data loader
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        # Validation data
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(self.device)
            y_val_tensor = torch.tensor(y_val, dtype=torch.long).to(self.device)
        else:
            X_val_tensor = None
            y_val_tensor = None
        
        # Training loop
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None
        
        for epoch in range(self.max_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item() * batch_X.size(0)
            
            train_loss /= len(dataset)
            self.history_["train_loss"].append(train_loss)
            
            # Validation phase
            if X_val_tensor is not None:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_tensor)
                    val_loss = self.criterion(val_outputs, y_val_tensor).item()
                
                self.history_["val_loss"].append(val_loss)
                
                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = self.model.state_dict().copy()
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= self.early_stopping_patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}/{self.max_epochs} - "
                          f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}/{self.max_epochs} - "
                          f"Train Loss: {train_loss:.4f}")
        
        # Restore best model if early stopping was used
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Features to predict
            
        Returns:
            Array of shape (n_samples, 2) with class probabilities
        """
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            logits = self.model(X_tensor)
            probs = torch.softmax(logits, dim=1)
        
        return probs.cpu().numpy()
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Features to predict
            
        Returns:
            Array of predicted labels
        """
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
    
    def get_params(self, deep: bool = True) -> dict:
        """Get parameters for this estimator (sklearn compatibility)."""
        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "early_stopping_patience": self.early_stopping_patience,
            "random_state": self.random_state,
            "device": self.device,
        }
    
    def set_params(self, **params) -> "TorchMLPClassifier":
        """Set parameters for this estimator (sklearn compatibility)."""
        for key, value in params.items():
            setattr(self, key, value)
        self._build_model()
        return self


def get_torch_mlp_classifier(input_dim: int, **kwargs) -> TorchMLPClassifier:
    """
    Factory function to create a TorchMLPClassifier.
    
    Args:
        input_dim: Number of input features
        **kwargs: Override default configuration parameters
        
    Returns:
        Configured TorchMLPClassifier instance
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is not installed. Install with: pip install torch"
        )
    
    return TorchMLPClassifier(input_dim=input_dim, **kwargs)


def check_availability() -> bool:
    """Check if PyTorch is available."""
    return TORCH_AVAILABLE


if __name__ == "__main__":
    # Test PyTorch MLP
    print("Testing PyTorch MLP classifier...")
    
    if not TORCH_AVAILABLE:
        print("PyTorch not available. Skipping test.")
    else:
        # Create dummy data
        np.random.seed(42)
        X = np.random.rand(200, 30).astype(np.float32)
        y = np.random.randint(0, 2, 200)
        
        # Split
        X_train, X_val, X_test = X[:140], X[140:170], X[170:]
        y_train, y_val, y_test = y[:140], y[140:170], y[170:]
        
        # Create and train model
        clf = TorchMLPClassifier(input_dim=30, max_epochs=30)
        print(f"Device: {clf.device}")
        print(f"Parameters: {clf.get_params()}")
        
        clf.fit(X_train, y_train, X_val, y_val, verbose=True)
        
        # Evaluate
        y_pred = clf.predict(X_test)
        acc = (y_pred == y_test).mean()
        print(f"\nTest accuracy: {acc:.4f}")
        
        # Probabilities
        probs = clf.predict_proba(X_test)
        print(f"Sample probabilities: {probs[:3]}")


