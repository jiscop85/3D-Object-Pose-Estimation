"""
Visualization utilities for pose estimation results
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Any
from .utils import draw_keypoints, draw_skeleton

class PoseVisualizer:
    """Visualization for pose estimation results"""
    
    @staticmethod
    def visualize_human_pose(image: np.ndarray, 
                           keypoints: np.ndarray,
                           skeleton_pairs: List[Tuple[int, int]],
                           config: Dict[str, Any]) -> np.ndarray:
        """Visualize human pose with keypoints and skeleton"""
        result = image.copy()
        
        # Draw skeleton if enabled
        if config.get('visualization', {}).get('draw_skeleton', True):
            skeleton_color = config.get('visualization', {}).get('skeleton_color', [0, 255, 0])
            result = draw_skeleton(result, keypoints, skeleton_pairs, 
                                 tuple(skeleton_color))
        
        # Draw keypoints
        if config.get('visualization', {}).get('draw_keypoints', True):
            keypoint_color = config.get('visualization', {}).get('keypoint_color', [0, 0, 255])
            result = draw_keypoints(result, keypoints, 
                                   color=tuple(keypoint_color))
        
        return result
    
    @staticmethod
    def visualize_object_pose(image: np.ndarray,
                            corners_3d: np.ndarray,
                            config: Dict[str, Any]) -> np.ndarray:
        """Visualize object pose with bounding box"""
        result = image.copy()
        
        if config.get('visualization', {}).get('draw_bounding_boxes', True):
            bbox_color = config.get('visualization', {}).get('skeleton_color', [0, 255, 0])
            
            # Draw 3D bounding box edges
            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),  # Bottom face
                (4, 5), (5, 6), (6, 7), (7, 4),  # Top face
                (0, 4), (1, 5), (2, 6), (3, 7)   # Vertical edges
            ]
            
            for edge in edges:
                p1 = corners_3d[edge[0], :2]
                p2 = corners_3d[edge[1], :2]
                cv2.line(result, (int(p1[0]), int(p1[1])), 
                        (int(p2[0]), int(p2[1])), 
                        tuple(bbox_color), 2)
        
        return result
    
    @staticmethod
    def visualize_unified(image: np.ndarray,
                         human_keypoints: np.ndarray,
                         human_skeleton: List[Tuple[int, int]],
                         object_corners: np.ndarray,
                         config: Dict[str, Any]) -> np.ndarray:
        """Visualize both human and object poses"""
        result = image.copy()
        
        # Visualize human pose
        result = PoseVisualizer.visualize_human_pose(result, human_keypoints, 
                                                     human_skeleton, config)
        
        # Visualize object pose
        result = PoseVisualizer.visualize_object_pose(result, object_corners, config)
        
        return result
