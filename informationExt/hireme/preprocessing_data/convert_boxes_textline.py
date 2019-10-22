import xmltodict

dict_map = {'info':'tag_info',
            'exp':'tag_exp',
            'edu':'tag_edu',
            'skill':'tag_skill',
            'sum':'tag_summary',
            'cert':'tag_edu',
            'obj':'tag_objective',
            'award':'tag_honor_award',
            'lang':'tag_lang',
            'public':'tag_publication',
            'project':'tag_exp',
            'course':'tag_edu',
            }


def area_overlap(textline, box):
    txmin, tymin, txmax, tymax = textline
    bxmin, bymin, bxmax, bymax = box
    dx = min(txmax, bxmax) - max(txmin, bxmin)
    dy = min(tymax, bymax) - max(tymin, bymin)
    intersection = 0
    if (dx >= 0) and (dy >= 0):
        intersection = dx * dy
    area_textline = (txmax-txmin)*(tymax-tymin)

    return 1.0*intersection/(area_textline+1e-6)


def find_boxes(f):
    try:
        with open(f) as fd:
            doc = xmltodict.parse(fd.read())
            objects = doc['annotation']['object']
    except:
        print("no file to read" , f )
        return []
    size = doc['annotation']['size']
    width = int(size['width'])
    height = int(size['height'])
    objs = []

    if isinstance(objects, dict):
        objects = [objects]

    for obj in objects:
        if not isinstance(obj, dict):
            print(f, doc['annotation']['object'])
            continue
        name = obj['name']
        bndbox = obj['bndbox']
        xmin = int(bndbox['xmin'])  # skip
        ymin = height - int(bndbox['ymin'])
        xmax = int(bndbox['xmax'])  # skip
        ymax = height - int(bndbox['ymax'])
        objs.append({'name': name, 'bndbox': (xmin, ymax, xmax, ymin)})
    return objs


def get_tag(textline, boxes):

    label = None
    max_overlab_area = -1
    for box in boxes:
        v = area_overlap(textline, box['bndbox'])
        if v>= max_overlab_area:
            max_overlab_area = v
            label = box['name']
    if max_overlab_area<0.90:
        label = None

    return dict_map.get(label)