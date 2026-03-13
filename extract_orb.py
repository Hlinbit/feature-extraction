import cv2
import numpy as np
import argparse
import json
from pathlib import Path


SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
KEYPOINT_COLOR = (0, 0, 255)


def extract_orb_features(image_path, n_features=500):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        print(f"Error: Cannot read image '{image_path}'")
        return None, None, None
    
    orb = cv2.ORB_create(nfeatures=n_features)
    keypoints, descriptors = orb.detectAndCompute(image, None)
    
    return keypoints, descriptors, image.shape[:2]


def keypoints_to_dict(keypoints):
    return [
        {
            'pt': kp.pt,
            'size': kp.size,
            'angle': kp.angle,
            'response': kp.response,
            'octave': kp.octave,
            'class_id': kp.class_id
        }
        for kp in keypoints
    ]


def save_features(features_path, keypoints, descriptors, image_shape):
    features_path = Path(features_path)
    features_path.parent.mkdir(parents=True, exist_ok=True)
    
    data = {
        'image_shape': list(image_shape),
        'n_features': len(keypoints),
        'keypoints': keypoints_to_dict(keypoints),
    }
    
    with open(features_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    if descriptors is not None:
        np.save(features_path.with_suffix('.npy'), descriptors)
    
    return str(features_path)


def visualize_features(image_path, keypoints, output_path=None):
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Cannot read image '{image_path}'")
        return False
    
    result = cv2.drawKeypoints(image, keypoints, None, color=KEYPOINT_COLOR, flags=0)
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), result)
        print(f"  Visual: {output_path}")
        return True
    return True


def is_image_file(filepath):
    return Path(filepath).suffix.lower() in SUPPORTED_EXTENSIONS


def get_output_paths(image_file, input_dir, output_dir, prefix=None):
    if input_dir:
        input_path = Path(input_dir)
        try:
            relative_path = Path(image_file).relative_to(input_path)
            output_subdir = Path(output_dir) / relative_path.parent
        except ValueError:
            output_subdir = Path(output_dir)
    else:
        output_subdir = Path(output_dir)
    
    output_subdir.mkdir(parents=True, exist_ok=True)
    
    stem = image_file.stem
    if prefix:
        filename = f"{prefix}_{stem}"
    else:
        filename = f"orb_{stem}"
    
    return {
        'visual': output_subdir / f"{filename}.png",
        'features': output_subdir / f"{filename}.json",
        'descriptors': output_subdir / f"{filename}.npy"
    }


def process_directory(input_dir, output_dir=None, n_features=500, prefix=None, export_features=False):
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"Error: Input directory '{input_dir}' does not exist")
        return [], 0, 0
    
    image_files = sorted([f for f in input_path.iterdir() if f.is_file() and is_image_file(f)])
    
    if not image_files:
        print(f"No supported image files found in '{input_dir}'")
        return [], 0, 0
    
    print(f"Input: {input_dir} ({len(image_files)} images)")
    
    results = []
    success_count = 0
    fail_count = 0
    
    for image_file in image_files:
        keypoints, descriptors, image_shape = extract_orb_features(str(image_file), n_features)
        
        if keypoints is not None:
            print(f"  {image_file.name}: {len(keypoints)} features")
            
            result = {
                'input': str(image_file),
                'features': len(keypoints),
                'descriptor_shape': list(descriptors.shape) if descriptors is not None else None,
            }
            
            if output_dir:
                output_paths = get_output_paths(image_file, input_dir, output_dir, prefix)
                
                if export_features and descriptors is not None:
                    features_path = save_features(
                        output_paths['features'], keypoints, descriptors, image_shape
                    )
                    result['features_file'] = features_path
                    result['descriptors_file'] = str(output_paths['descriptors'])
                    print(f"  Features: {output_paths['features']}")
                    print(f"  Descriptors: {output_paths['descriptors']}")
                
                visualize_features(str(image_file), keypoints, output_paths['visual'])
                result['visual'] = str(output_paths['visual'])
            else:
                visualize_features(str(image_file), keypoints)
            
            results.append(result)
            success_count += 1
        else:
            fail_count += 1
    
    return results, success_count, fail_count


def main():
    parser = argparse.ArgumentParser(
        description='Extract ORB features from images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python extract_orb.py -i image.jpg -o output/
  python extract_orb.py -i ./images/ -o ./output/ --features
  python extract_orb.py -i ./cat/ -i ./dog/ -o ./results/ --features
  python extract_orb.py -i ./images/ -o ./output/ -n 1000 --features
        """
    )
    
    parser.add_argument('-i', '--input', action='append',
                        help='Input image path or directory')
    parser.add_argument('-o', '--output',
                        help='Output directory for processed images')
    parser.add_argument('-n', '--n-features', type=int, default=500,
                        help='Maximum number of ORB features (default: 500)')
    parser.add_argument('--features', action='store_true',
                        help='Export features to JSON + NPY files')
    parser.add_argument('--prefix',
                        help='Prefix for output filenames')
    
    args = parser.parse_args()
    
    if not args.input:
        parser.print_help()
        return
    
    all_results = []
    total_success = 0
    total_fail = 0
    
    for input_path in args.input:
        path = Path(input_path)
        
        if path.is_dir():
            prefix = args.prefix if args.prefix else path.name
            results, success, fail = process_directory(
                input_path, args.output, args.n_features, prefix, args.features
            )
            all_results.extend(results)
            total_success += success
            total_fail += fail
        elif path.is_file():
            if is_image_file(input_path):
                keypoints, descriptors, image_shape = extract_orb_features(input_path, args.n_features)
                
                if keypoints is not None:
                    print(f"{path.name}: {len(keypoints)} features")
                    
                    result = {
                        'input': str(path),
                        'features': len(keypoints),
                        'descriptor_shape': list(descriptors.shape) if descriptors is not None else None,
                    }
                    
                    if args.output and args.features:
                        output_paths = get_output_paths(path, None, args.output, args.prefix)
                        save_features(output_paths['features'], keypoints, descriptors, image_shape)
                        result['features_file'] = str(output_paths['features'])
                        result['descriptors_file'] = str(output_paths['descriptors'])
                        print(f"  Features: {output_paths['features']}")
                    
                    if args.output:
                        output_paths = get_output_paths(path, None, args.output, args.prefix)
                        visualize_features(input_path, keypoints, output_paths['visual'])
                        result['visual'] = str(output_paths['visual'])
                    else:
                        visualize_features(input_path, keypoints)
                    
                    all_results.append(result)
                    total_success += 1
                else:
                    total_fail += 1
            else:
                print(f"Error: Unsupported file type '{input_path}'")
                total_fail += 1
        else:
            print(f"Error: Input path '{input_path}' does not exist")
            total_fail += 1
    
    if all_results:
        print(f"\nSummary: {total_success} succeeded, {total_fail} failed")
        
        report = {
            'total_processed': len(all_results),
            'success': total_success,
            'failed': total_fail,
            'n_features': args.n_features,
            'results': all_results
        }
        
        if args.output:
            report_path = Path(args.output) / 'report.json'
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
