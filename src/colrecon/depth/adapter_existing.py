"""Adapter for existing monocular depth estimation model."""

import numpy as np
from typing import Dict, Any, List, Callable, Optional, Tuple
from PIL import Image

from .base import DepthEstimator


class ExistingModelDepthEstimator(DepthEstimator):
    """Adapter for an existing monocular depth estimation model.
    
    This class wraps a user-provided depth estimation function to fit
    the DepthEstimator interface.
    """
    
    def __init__(
        self,
        depth_model_fn: Callable[[np.ndarray], Tuple[np.ndarray, Dict[str, Any]]],
        model_info: Optional[Dict[str, Any]] = None,
        batch_size: int = 1,
        device: str = 'cpu'
    ):
        """Initialize the adapter with a user-provided depth model function.
        
        Args:
            depth_model_fn: Function that takes an RGB image and returns (depth_map, metadata)
            model_info: Optional information about the depth model
            batch_size: Batch size for inference
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.depth_model_fn = depth_model_fn
        self.model_info = model_info or {
            'name': 'UserProvidedDepthModel',
            'description': 'User-provided depth estimation model',
            'version': 'unknown',
            'input_size': 'variable',
        }
        self.batch_size = batch_size
        self.device = device
    
    def predict(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Predict depth map from a single RGB image.
        
        Args:
            image: RGB image as numpy array (H, W, 3) or (H, W)
            
        Returns:
            Tuple of (depth_map, metadata)
        """
        # Validate input
        if not isinstance(image, np.ndarray):
            raise ValueError("Input image must be a numpy array")
        
        if len(image.shape) not in [2, 3]:
            raise ValueError("Input image must be 2D (grayscale) or 3D (RGB)")
        
        if len(image.shape) == 3 and image.shape[2] not in [1, 3]:
            raise ValueError("RGB image must have 1 or 3 channels")
        
        # Call the user-provided function
        depth_map, metadata = self.depth_model_fn(image)
        
        # Validate output
        if not isinstance(depth_map, np.ndarray):
            raise ValueError("Depth model must return a numpy array")
        
        if len(depth_map.shape) != 2:
            raise ValueError("Depth map must be 2D (H, W)")
        
        # Add common metadata
        metadata.update({
            'model_name': self.model_info['name'],
            'input_image_shape': image.shape,
            'depth_map_shape': depth_map.shape,
            'device_used': self.device,
            'prediction_method': 'user_provided',
        })
        
        return depth_map, metadata
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
        """Predict depth maps for a batch of images.
        
        Args:
            images: List of RGB images as numpy arrays
            
        Returns:
            List of (depth_map, metadata) tuples
        """
        # For now, process images one by one
        # TODO: Implement proper batching if the underlying model supports it
        results = []
        
        for i, image in enumerate(images):
            try:
                depth_map, metadata = self.predict(image)
                metadata['batch_index'] = i
                results.append((depth_map, metadata))
            except Exception as e:
                # Create a dummy depth map for failed predictions
                height, width = image.shape[:2]
                depth_map = np.zeros((height, width), dtype=np.float32)
                metadata = {
                    'model_name': self.model_info['name'],
                    'batch_index': i,
                    'error': str(e),
                    'prediction_method': 'user_provided_failed',
                }
                results.append((depth_map, metadata))
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the depth model."""
        info = self.model_info.copy()
        info.update({
            'adapter_type': 'ExistingModelDepthEstimator',
            'batch_size': self.batch_size,
            'device': self.device,
        })
        return info
    
    @classmethod
    def create_from_torch(cls, model: Any, device: str = 'cpu'):
        """Create adapter from a PyTorch model.
        
        Args:
            model: PyTorch depth estimation model
            device: Device to run inference on
            
        Returns:
            ExistingModelDepthEstimator instance
        """
        def torch_depth_fn(image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
            import torch
            import torch.nn.functional as F
            
            # Convert numpy array to PIL Image if needed
            if isinstance(image, np.ndarray):
                if len(image.shape) == 3:
                    # Convert RGB to PIL
                    pil_image = Image.fromarray(image.astype(np.uint8))
                else:
                    # Convert grayscale to PIL
                    pil_image = Image.fromarray(image.astype(np.uint8))
                
                # Convert to tensor
                image_tensor = F.to_tensor(pil_image).to(device)
                
                # Add batch dimension
                image_tensor = image_tensor.unsqueeze(0)
                
                # Run inference
                with torch.no_grad():
                    depth_tensor = model(image_tensor)
                
                # Convert back to numpy
                depth_map = depth_tensor.squeeze().cpu().numpy()
                
                metadata = {
                    'framework': 'pytorch',
                    'model_type': type(model).__name__,
                }
                
                return depth_map, metadata
        
        model_info = {
            'name': f'PyTorch_{type(model).__name__}',
            'description': 'PyTorch depth estimation model',
            'framework': 'pytorch',
        }
        
        return cls(torch_depth_fn, model_info, device=device)
    
    @classmethod
    def create_from_onnx(cls, model: Any, device: str = 'cpu'):
        """Create adapter from an ONNX model.
        
        Args:
            model: ONNX depth estimation model
            device: Device to run inference on
            
        Returns:
            ExistingModelDepthEstimator instance
        """
        import onnxruntime as ort
        
        # Create ONNX session
        sess = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
        
        def onnx_depth_fn(image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
            # Preprocess image
            if len(image.shape) == 3:
                # Convert RGB to expected format
                input_image = image.transpose(2, 0, 1).astype(np.float32) / 255.0
            else:
                # Convert grayscale to RGB
                input_image = np.stack([image.astype(np.float32) / 255.0] * 3, axis=0)
            
            # Add batch dimension
            input_image = input_image[np.newaxis, ...]
            
            # Run inference
            outputs = sess.run(None, {'input': input_image})
            depth_map = outputs[0][0, 0]  # Assuming output shape is [1, 1, H, W]
            
            metadata = {
                'framework': 'onnx',
                'model_type': 'ONNXModel',
            }
            
            return depth_map, metadata
        
        model_info = {
            'name': 'ONNX_Depth_Model',
            'description': 'ONNX depth estimation model',
            'framework': 'onnx',
        }
        
        return cls(onnx_depth_fn, model_info, device=device)