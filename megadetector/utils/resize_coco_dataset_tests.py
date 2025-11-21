import os
import shutil
import tempfile
import json
import pytest
from PIL import Image

from megadetector.data_management.resize_coco_dataset import resize_coco_dataset

def create_dummy_coco_dataset(image_dir, image_specs, annotations, coco_path):
    images = []
    for i, (filename, size) in enumerate(image_specs):
        img_path = os.path.join(image_dir, filename)
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        im = Image.new('RGB', size, color=(i*40 % 255, i*80 % 255, i*120 % 255))
        im.save(img_path)
        images.append({
            'id': i,
            'file_name': filename,
            'width': size[0],
            'height': size[1]
        })
    coco = {
        'images': images,
        'annotations': annotations,
        'categories': [{'id': 1, 'name': 'cat'}]
    }
    with open(coco_path, 'w') as f:
        json.dump(coco, f)
    return coco

def read_coco(path):
    with open(path) as f:
        return json.load(f)

def get_image_size(path):
    with Image.open(path) as im:
        return im.size

@pytest.mark.parametrize("target_size,correct_handling", [((100, 100), 'copy'), ((100, 100), 'rewrite'), ((-1, -1), 'copy'), ((-1, -1), 'rewrite')])
def test_resize_basic(target_size, correct_handling):
    with tempfile.TemporaryDirectory() as tmp:
        in_dir = os.path.join(tmp, 'in')
        out_dir = os.path.join(tmp, 'out')
        os.makedirs(in_dir)
        img_specs = [('a.jpg', (200, 300)), ('b.jpg', (400, 100))]
        anns = [
            {'id': 0, 'image_id': 0, 'bbox': [10, 20, 50, 60], 'category_id': 1},
            {'id': 1, 'image_id': 1, 'bbox': [5, 5, 20, 10], 'category_id': 1}
        ]
        coco_path = os.path.join(tmp, 'coco.json')
        out_json = os.path.join(tmp, 'out.json')
        create_dummy_coco_dataset(in_dir, img_specs, anns, coco_path)
        d = resize_coco_dataset(in_dir, coco_path, out_dir, out_json, target_size=target_size, correct_size_image_handling=correct_handling)
        out_coco = read_coco(out_json)
        for im in out_coco['images']:
            if target_size == (-1, -1):
                orig = [s for s in img_specs if s[0] == im['file_name']][0][1]
                assert (im['width'], im['height']) == orig
            else:
                assert (im['width'], im['height']) == target_size
            out_img_path = os.path.join(out_dir, im['file_name'])
            assert os.path.exists(out_img_path)
            assert get_image_size(out_img_path) == (im['width'], im['height'])
        # Check bbox scaling
        for ann in out_coco['annotations']:
            im = [i for i in out_coco['images'] if i['id'] == ann['image_id']][0]
            orig = [s for s in img_specs if s[0] == im['file_name']][0][1]
            scale_x = im['width'] / orig[0]
            scale_y = im['height'] / orig[1]
            orig_ann = [a for a in anns if a['id'] == ann['id']][0]
            expected_bbox = [orig_ann['bbox'][0]*scale_x, orig_ann['bbox'][1]*scale_y, orig_ann['bbox'][2]*scale_x, orig_ann['bbox'][3]*scale_y]
            assert pytest.approx(ann['bbox'], rel=1e-3) == expected_bbox

@pytest.mark.parametrize("n_workers,pool_type", [(1, 'thread'), (2, 'thread'), (2, 'process')])
def test_resize_parallel(n_workers, pool_type):
    with tempfile.TemporaryDirectory() as tmp:
        in_dir = os.path.join(tmp, 'in')
        out_dir = os.path.join(tmp, 'out')
        os.makedirs(in_dir)
        img_specs = [('a.jpg', (200, 300)), ('b.jpg', (400, 100)), ('c.jpg', (50, 50))]
        anns = [
            {'id': 0, 'image_id': 0, 'bbox': [10, 20, 50, 60], 'category_id': 1},
            {'id': 1, 'image_id': 1, 'bbox': [5, 5, 20, 10], 'category_id': 1},
            {'id': 2, 'image_id': 2, 'bbox': [1, 1, 10, 10], 'category_id': 1}
        ]
        coco_path = os.path.join(tmp, 'coco.json')
        out_json = os.path.join(tmp, 'out.json')
        create_dummy_coco_dataset(in_dir, img_specs, anns, coco_path)
        d = resize_coco_dataset(in_dir, coco_path, out_dir, out_json, target_size=(100, 100), n_workers=n_workers, pool_type=pool_type)
        out_coco = read_coco(out_json)
        for im in out_coco['images']:
            assert (im['width'], im['height']) == (100, 100)
            out_img_path = os.path.join(out_dir, im['file_name'])
            assert os.path.exists(out_img_path)
            assert get_image_size(out_img_path) == (100, 100)

@pytest.mark.parametrize("bad_type", ['bad', 123, None])
def test_invalid_pool_type(bad_type):
    with tempfile.TemporaryDirectory() as tmp:
        in_dir = os.path.join(tmp, 'in')
        out_dir = os.path.join(tmp, 'out')
        os.makedirs(in_dir)
        img_specs = [('a.jpg', (200, 300))]
        anns = [{'id': 0, 'image_id': 0, 'bbox': [10, 20, 50, 60], 'category_id': 1}]
        coco_path = os.path.join(tmp, 'coco.json')
        out_json = os.path.join(tmp, 'out.json')
        create_dummy_coco_dataset(in_dir, img_specs, anns, coco_path)
        with pytest.raises(ValueError):
            resize_coco_dataset(in_dir, coco_path, out_dir, out_json, target_size=(100, 100), n_workers=2, pool_type=bad_type)

def test_missing_image_file():
    with tempfile.TemporaryDirectory() as tmp:
        in_dir = os.path.join(tmp, 'in')
        out_dir = os.path.join(tmp, 'out')
        os.makedirs(in_dir)
        img_specs = [('a.jpg', (200, 300)), ('missing.jpg', (100, 100))]
        anns = [{'id': 0, 'image_id': 0, 'bbox': [10, 20, 50, 60], 'category_id': 1},
                {'id': 1, 'image_id': 1, 'bbox': [1, 1, 10, 10], 'category_id': 1}]
        coco_path = os.path.join(tmp, 'coco.json')
        out_json = os.path.join(tmp, 'out.json')
        # Only create the first image
        create_dummy_coco_dataset(in_dir, [img_specs[0]], [anns[0]], coco_path)
        # Manually add the missing image entry
        with open(coco_path, 'r+') as f:
            coco = json.load(f)
            coco['images'].append({'id': 1, 'file_name': 'missing.jpg', 'width': 100, 'height': 100})
            coco['annotations'].append(anns[1])
            f.seek(0)
            json.dump(coco, f)
            f.truncate()
        with pytest.raises(AssertionError):
            resize_coco_dataset(in_dir, coco_path, out_dir, out_json, target_size=(100, 100))
