'''write annotations in the 'cvat 1.1' xml format (images and video variants).'''
import xml.etree.ElementTree as ET
from pathlib import Path

LABEL = 'vehicle'


def box_attributes(box: list[float]) -> dict[str, str]:
    '''cvat stores the unrotated box plus a clockwise rotation around its center.'''
    cx, cy, length, width, angle = box
    values = {'xtl': cx - length / 2, 'ytl': cy - width / 2,
              'xbr': cx + length / 2, 'ybr': cy + width / 2, 'rotation': angle % 360}
    return {k: f'{v:.2f}' for k, v in values.items()} | {'occluded': '0', 'z_order': '0'}


def read_box(node: ET.Element) -> list[float]:
    '''inverse of box_attributes: a cvat <box> as [cx, cy, length, width, angle].'''
    x1, y1, x2, y2 = (float(node.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr'))
    w, h, rot = x2 - x1, y2 - y1, float(node.get('rotation', 0))
    if w < h:
        w, h, rot = h, w, rot + 90
    return [(x1 + x2) / 2, (y1 + y2) / 2, w, h, (rot + 90) % 180 - 90]


def new_root() -> ET.Element:
    root = ET.Element('annotations')
    ET.SubElement(root, 'version').text = '1.1'
    return root


def save(root: ET.Element, path: Path) -> None:
    ET.indent(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)


def write_images(path: Path, frames: list[dict]) -> None:
    '''one <image> per frame, matched by file name on import.'''
    root = new_root()
    for number, frame in enumerate(frames):
        image = ET.SubElement(root, 'image', id=str(number), name=Path(frame['path']).name,
                              width=str(frame['width']), height=str(frame['height']))
        for det in frame['boxes']:
            ET.SubElement(image, 'box', label=LABEL, source='file',
                          attrib=box_attributes(det['box']))
    save(root, path)


def write_video(path: Path, tracks: list[dict], n_frames: int) -> None:
    '''sparse keyframes; cvat interpolates the frames in between.'''
    root = new_root()
    for track in tracks:
        node = ET.SubElement(root, 'track', id=str(track['id']), label=LABEL, source='file')
        for frame, box in track['keyframes']:
            ET.SubElement(node, 'box', frame=str(frame), outside='0', keyframe='1',
                          attrib=box_attributes(box))
        last_frame, last_box = track['keyframes'][-1]
        end = track['end']
        if end > last_frame:
            ET.SubElement(node, 'box', frame=str(end), outside='0', keyframe='1',
                          attrib=box_attributes(last_box))
        if end + 1 < n_frames:
            ET.SubElement(node, 'box', frame=str(end + 1), outside='1', keyframe='1',
                          attrib=box_attributes(last_box))
    save(root, path)
