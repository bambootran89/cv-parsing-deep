# -*- coding: utf-8 -*-
__author__ = 'Bamboo'

import json


def create_all_boxes(f, removed_frame_id = [329,330]):
    with open(f) as data_file:
        data = json.load(data_file)
        tags = dict([(d['id'], d['name']) for d in data['categories']])
        images = dict([(d['id'], (d['file_name'],d['height'],d['width'])) for d in data['images']])

        annotations={}
        for ano in data['annotations']:
            if ano['image_id'] in removed_frame_id:
                continue

            cur = annotations.get(images[ano['image_id']][0],[None,[]])
            d = {}
            d['name'] = tags[ano['category_id']]
            height, width = (images[ano['image_id']][1],images[ano['image_id']][2])

            xmin = ano['segmentation'][0][0]
            ymin = height - ano['segmentation'][0][1]
            xmax = ano['segmentation'][0][4]
            ymax = height - ano['segmentation'][0][5]
            cur[1]+=[{'name': tags[ano['category_id']], 'bndbox': (xmin, ymax, xmax, ymin)}]
            cur[0] = (height, width)

            annotations[images[ano['image_id']][0]] = cur

        return annotations


if __name__ == '__main__':
    annotations =  create_all_boxes("../../../cvat_data/vietnamese/vietnamese.json")
    print(annotations)