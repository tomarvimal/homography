from typing import Tuple, Dict

def get_ground_dimensions() -> Dict[str, Tuple[int, int]]:
    """
    Get basketball court ground truth coordinates for keypoint detection.
    
    Returns:
        Dict[str, Tuple[int, int]]: Dictionary mapping court feature names to (x, y) coordinates
    """
    try:
        ground_coords = {
            # Left side paint box
            'l_pb_left_up': (0, 228), 'l_pb_left_down': (0, 372), 'l_pb_right_up': (228, 228),
            'l_pb_right_down': (228, 372), 
            # Left side wide features
            'l_w2f_up': (0, 192), 'l_w2f_down': (0, 408),
            'l_teamb': (336, 0), 
            # Left 3-point line
            'l_3pt_up': (0, 40.125), 'l_3pt_down': (0, 559.875),
            # Left hoop
            'l_hoop_up': (48, 252), 'l_hoop_down': (48, 348), 
            # Left lane markers
            'l_2_wide1_up': (132, 228), 'l_2_wide2_up': (170, 228), 'l_2_wide3_up': (208, 228), 
            'l_2_wide1_down': (132, 372), 'l_2_wide2_down': (170, 372), 'l_2_wide3_down': (208, 372), 
            # Right side paint box
            'r_pb_left_up': (900, 228), 'r_pb_left_down': (900, 372), 'r_pb_right_up': (1128, 228), 
            'r_pb_right_down': (1128, 372), 
            # Right side wide features
            'r_w2f_up': (1128, 192), 'r_w2f_down': (1128, 408), 
            'r_teamb': (792, 0), 
            # Right 3-point line
            'r_3pt_up': (1128, 40.125), 'r_3pt_down': (1128, 559.875), 
            # Right hoop
            'r_hoop_up': (1080, 252), 'r_hoop_down': (1080, 348), 
            # Right lane markers
            'r_2_wide1_up': (996, 228), 'r_2_wide2_up': (960, 228), 'r_2_wide3_up': (924, 228), 
            'r_2_wide1_down': (996, 372), 'r_2_wide2_down': (960, 372), 'r_2_wide3_down': (924, 372)
        }
        return ground_coords
    
    except Exception as e:
        print(f"Error getting ground dimensions: {e}")
        return {}

def visualize_ground_dimensions() -> Dict[str, Tuple[int, int]]:
    """
    Get basketball court coordinates for visualization (includes center court and edge points).
    
    Returns:
        Dict[str, Tuple[int, int]]: Dictionary mapping court feature names to (x, y) coordinates
    """
    try:
        ground_coords = {
            # Left side features
            'l_pb_left_up': (0, 228), 'l_pb_left_down': (0, 372), 'l_pb_right_up': (228, 228),
            'l_pb_right_down': (228, 372), 'l_w2f_up': (0, 192), 'l_w2f_down': (0, 408),
            'l_teamb': (336, 0), 'l_3pt_up': (0, 40.125), 'l_3pt_down': (0, 559.875),
            'l_hoop_up': (48, 252), 'l_hoop_down': (48, 348), 'l_2_wide1_up': (132, 228),
            'l_2_wide2_up': (170, 228), 'l_2_wide3_up': (208, 228), 'l_2_wide1_down': (132, 372),
            'l_2_wide2_down': (170, 372), 'l_2_wide3_down': (208, 372),
            # Left edge points
            'l_top_pt': (0, 0), 'l_bottom_pt': (0, 600),
            # Center court
            'center_top': (564, 0), 'center_bottom': (564, 600),
            'center_circle_top': (564, 228), 'center_circle_bottom': (564, 372), 'center': (564, 300),
            # Right side features
            'r_pb_left_up': (900, 228), 'r_pb_left_down': (900, 372), 'r_pb_right_up': (1128, 228), 
            'r_pb_right_down': (1128, 372), 'r_w2f_up': (1128, 192), 'r_w2f_down': (1128, 408), 
            'r_teamb': (792, 0), 'r_3pt_up': (1128, 40.125), 'r_3pt_down': (1128, 559.875), 
            'r_hoop_up': (1080, 252), 'r_hoop_down': (1080, 348), 'r_2_wide1_up': (996, 228), 
            'r_2_wide2_up': (960, 228), 'r_2_wide3_up': (924, 228), 'r_2_wide1_down': (996, 372), 
            'r_2_wide2_down': (960, 372), 'r_2_wide3_down': (924, 372),
            # Right edge points
            'r_top_pt': (1128, 0), 'r_bottom_pt': (1128, 600),
        }
        return ground_coords
    
    except Exception as e:
        print(f"Error getting visualization dimensions: {e}")
        return {}


if __name__ == "__main__":
    """
    Main function to demonstrate basketball court coordinate retrieval.
    """
    try:
        # Get ground truth coordinates
        coords = get_ground_dimensions()
        print(f"Retrieved {len(coords)} court keypoints")
        
        # Get visualization coordinates
        vis_coords = visualize_ground_dimensions()
        print(f"Retrieved {len(vis_coords)} visualization keypoints")
        
        # Display sample coordinates
        print("\nSample coordinates:")
        for key, value in list(coords.items())[:5]:
            print(f"  {key}: {value}")
            
    except Exception as e:
        print(f"Error in main execution: {e}")