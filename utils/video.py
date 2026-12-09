import os
import sys
import cv2
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

def frames_already_extracted(output_dir):
    """Check if frames have already been extracted.
    
    Args:
        output_dir (str): Directory path to check for existing .jpg frame files
    """
    try:
        if not os.path.exists(output_dir):
            return False
        frame_files = [f for f in os.listdir(output_dir) if f.endswith('.jpg')]
        return len(frame_files) > 0
    except (OSError, PermissionError) as e:
        print(f"❌ Error checking frames directory: {e}")
        return False

def extract_frames_with_opencv(video_path, output_dir, start_frame=-1, end_frame=sys.maxsize):
    """Extracts frames from a video using OpenCV and saves them as JPGs.
    
    Args:
        video_path (str): Path to input video file
        output_dir (str): Directory where extracted frames will be saved
        start_frame (int): First frame to extract (0-indexed, -1 means start from frame 0)
        end_frame (int): Last frame to extract (exclusive, default sys.maxsize for all frames)
        
    Returns:
        int: Number of frames successfully extracted
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Handle default start_frame value
        if start_frame == -1:
            start_frame = 0
            
        # Validate frame range
        if start_frame < 0:
            print(f"❌ Invalid start_frame: {start_frame}. Must be >= 0")
            return 0
        if end_frame <= start_frame:
            print(f"❌ Invalid range: end_frame ({end_frame}) must be > start_frame ({start_frame})")
            return 0
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {video_path}")
            return 0
        
        # Get total frame count for validation
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"📹 Video has {total_frames} total frames")
        
        frame_count = 0
        extracted_count = 0

        def _convert_and_save(frame_bgr, frame_path):
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            Image.fromarray(frame_rgb).save(frame_path)

        # cap.read() must stay sequential (VideoCapture is stateful), but the
        # BGR->RGB convert + JPEG encode + write is independent per frame and
        # was previously blocking the read loop. Dispatch it to a thread pool
        # instead -- both PIL's save() and cv2's cvtColor release the GIL, so
        # this overlaps real CPU work with the next frame's decode instead of
        # doing it all sequentially. Output is identical: same bytes, same
        # filenames, only the wall-clock order of writes changes.
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = []
            while True:
                ret, frame = cap.read()
                if not ret:  # End of video
                    break

                # Stop if we've reached the end frame
                if frame_count >= end_frame:
                    break

                # Only process frames within the specified range
                if frame_count >= start_frame:
                    frame_filename = f"frame_{extracted_count:05d}.jpg"
                    frame_path = os.path.join(output_dir, frame_filename)
                    futures.append(pool.submit(_convert_and_save, frame, frame_path))
                    extracted_count += 1

                frame_count += 1

            for f in futures:
                f.result()

        cap.release()
        print(f"✅ Extracted {extracted_count} frames to {output_dir}")
        return extracted_count
        
    except (cv2.error, OSError, PermissionError) as e:
        print(f"❌ Error during frame extraction: {e}")
        if 'cap' in locals():
            cap.release()
        return 0
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        if 'cap' in locals():
            cap.release()
        return 0


if __name__ == "__main__":
    try:
        video_path = "path/to/your/video.mp4"  # Replace with actual path
        output_dir = "extracted_frames"
        
        # Check if frames already exist
        if frames_already_extracted(output_dir):
            print(f"✅ Frames already exist in {output_dir}")
        
        # Extract frames
        frame_count = extract_frames_with_opencv(video_path, output_dir)
        
        if frame_count > 0:
            print(f"✅ Successfully extracted {frame_count} frames")
        else:
            print("❌ No frames extracted")
            
    except KeyboardInterrupt:
        print("\n❌ Process interrupted by user")
    except Exception as e:
        print(f"❌ Main execution error: {e}")