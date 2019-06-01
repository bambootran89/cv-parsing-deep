#!venv/bin/python
# -*- coding: utf-8 -*-

"""
Filename: graph_utils.py
ultilities for graph
"""


__author__ = 'Bamboo'


import numpy as np
import re


def check_intersect_range(x1, l1, x2, l2):
    if x1 > x2:
        x1, x2 = x2, x1
        l1, l2 = l2, l1
    return (x1+l1) > x2


def get_intersect_range(x1, l1, x2, l2):
    if x1 > x2:
        x1, x2 = x2, x1
        l1, l2 = l2, l1
    if not check_intersect_range(x1, l1, x2, l2):
        return 0
    if (x1 + l1) > (x2+l2):
        return l2
    else:
        return x1 + l1 - x2


def check_intersect_horizontal_proj(bbox1, bbox2):
    return check_intersect_range(bbox1[1], bbox1[3], bbox2[1], bbox2[3])


def check_intersect_vertical_proj(bbox1, bbox2):
    return check_intersect_range(bbox1[0], bbox1[2], bbox2[0], bbox2[2])


def get_intersect_range_horizontal_proj(bbox1, bbox2):
    return get_intersect_range(bbox1[1], bbox1[3], bbox2[1], bbox2[3])


def get_intersect_range_vertical_proj(bbox1, bbox2):
    return get_intersect_range(bbox1[0], bbox1[2], bbox2[0], bbox2[2])


class CellNode(object):

    threshhold_really_horizontal = 2.0
    threshold_really_vertical = 0.2

    def __init__(self, ref_image, x, y, w, h, is_sub=False):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.is_sub = is_sub
        self.parent = None
        self.drawed_rel = False

        # Get cell background

        self.list_texts = []
        self.sub_lines = []

        # Init adjacent
        self.lefts = []
        self.rights = []
        self.tops = []
        self.bottoms = []
        self.is_master_key = False
        self.is_value = False
        self.parent_key = []
        self.children_key = []
        self.drawed = False
        self.ocr_value = ""
        self.is_column_header = False
        self.column_header = None
        self.col = None
        self.row = None
        self.confidence = None

    def get_text(self):
        if self.is_sub:
            return ''.join([text for text in self.list_texts])
        else:
            return ' '.join([subline.get_text()
                             for subline in self.sub_lines])

    def get_aspect_ratio(self):
        return self.w/self.h

    def is_really_horizontal_cell(self):
        return self.get_aspect_ratio() > CellNode.threshhold_really_horizontal

    def is_really_vertical_cell(self):
        return self.get_aspect_ratio() < CellNode.threshold_really_vertical

    def get_bbox(self):
        return (self.x, self.y, self.w, self.h)

    def get_real_sub_lines(self):
        if len(self.sub_lines) == 0:
            if self.is_sub:
                return [self]
            else:
                return []
        else:
            return_list = []
            if self.is_sub:
                return_list.append(self)
            for child in self.sub_lines:
                return_list.extend(child.get_real_sub_lines())
            return return_list

    def is_left_of(self, other_cell, ref_cells):
        """Check if this cell is directly left of
        other cell given a set of full cells sorted"""
        # 0. Check if other_cell in self.rights
        if other_cell in self.rights:
            return True

        if other_cell.x < self.x or not check_intersect_horizontal_proj(
                self.get_bbox(), other_cell.get_bbox()
        ):
            return False
        if get_intersect_range_horizontal_proj(
            self.get_bbox(), other_cell.get_bbox()
        ) > 0.9*min(self.h, other_cell.h):
            if other_cell.x - self.x < 0.1*min(self.w, other_cell.w):
                return True

        # => right now: other cell is on the right and intersect on projection
        # horizontal side

        if len(ref_cells) == 0:
            return True

        # 1. get all cells on the right of this cell.
        # meaning all cells that have overlapping regions with this cell
        # and lie to the right
        ref_cells = [cell for cell in ref_cells
                     if check_intersect_horizontal_proj(
                         self.get_bbox(), cell.get_bbox()) and
                     (cell.x + cell.w) < other_cell.x + other_cell.w*0.1 and
                     cell.x >= (self.x+self.w*0.8) and
                     check_intersect_horizontal_proj(
                         self.get_bbox(), cell.get_bbox())
                     ]
        # 2. filters all the small overlapping cells
        ref_cells = [cell for cell in ref_cells
                     if get_intersect_range_horizontal_proj(
                         self.get_bbox(),
                         cell.get_bbox()
                     ) > min(self.h, cell.h) / 5]
        ref_cells = [cell for cell in ref_cells
                     if
                     get_intersect_range_horizontal_proj(
                         cell.get_bbox(),
                         other_cell.get_bbox()
                     ) > other_cell.h / 2 or
                     get_intersect_range_horizontal_proj(
                         self.get_bbox(),
                         cell.get_bbox()
                     ) > min(cell.h, self.h)*0.8
                     ]

        # 3. Check if there are any cells lies between this and other_cell
        if len(ref_cells) > 0:
            return False

        # 4. return results
        return True

    def is_right_of(self, other_cell, ref_cells):
        return other_cell.is_left_of(self, ref_cells)

    def is_top_of(self, other_cell, ref_cells):
        """Check if this cell is directly left of
        other cell given a set of full cells sorted"""
        # 0. Check if other_cell in self.rights
        if other_cell in self.bottoms:
            return True

        if other_cell.y < self.y or not check_intersect_vertical_proj(
                self.get_bbox(), other_cell.get_bbox()):
            return False

        if get_intersect_range_vertical_proj(
            self.get_bbox(), other_cell.get_bbox()) < min(
                self.w, other_cell.w)/5:
            return False
        # => right now: other cell is on the right and intersect on projection
        # horizontal side

        if len(ref_cells) == 0:
            return True

        # 1. get all cells on the right of this cell.
        # meaning all cells that have overlapping regions with this cell
        # and lie to the right
        ref_cells = [cell for cell in ref_cells
                     if check_intersect_vertical_proj(
                         self.get_bbox(), cell.get_bbox()) and
                     (cell.y + cell.h) < other_cell.y + other_cell.h*0.1 and
                     cell.y >= (self.y+self.h*0.8) and
                     check_intersect_vertical_proj(
                         self.get_bbox(), cell.get_bbox())
                     ]
        # 2. filters all the small overlapping cells
        ref_cells = [cell for cell in ref_cells
                     if
                     get_intersect_range_vertical_proj(
                         self.get_bbox(),
                         cell.get_bbox()
                     ) > min(self.w, cell.w) / 5]
        ref_cells = [cell for cell in ref_cells
                     if get_intersect_range_vertical_proj(
                         cell.get_bbox(),
                         other_cell.get_bbox()
                     ) > other_cell.w / 2 or
                     get_intersect_range_vertical_proj(self.get_bbox(),
                                                       cell.get_bbox()
                                                       ) >
                     min(self.w, cell.w)*0.8
                     ]

        # 3. Check if there are any cells lies between this and other_cell
        if len(ref_cells) > 0:
            return False

        # 4. return result
        return True

    def set_text(self, text):
        self.ocr_value = text
        self.list_texts = [text]

    def __getitem__(self, key):
        return self.get_bbox()[key]


def get_cell_from_cell_dict(cell_dict, img):
    table_cell_name_re = re.compile('table[0-9]+_cell[0-9]+$')
    cell_list = []
    list_sub_cell = []
    for key in cell_dict:
        # Initialize new cell
        if key == 'form_type' or 'processing_time' in key or 'line' not in key:
            continue
        cell_bbox = cell_dict[key]['location']
        new_cell = CellNode(
            img, cell_bbox[1],
            cell_bbox[0],
            cell_bbox[3] - cell_bbox[1]+1,
            cell_bbox[2] - cell_bbox[0]+1
        )
        new_cell.ocr_value = cell_dict[key].get('value', '')
        new_cell.list_texts = [cell_dict[key].get('value', '')]
        new_cell.confidence = cell_dict[key].get( 'confidence', '')
        if new_cell.w < 10 or new_cell.h < 10:
            continue
        if table_cell_name_re.match(key) is None:
            list_sub_cell.append(new_cell)
            list_sub_cell[-1].name = key
            list_sub_cell[-1].is_sub = True
        else:
            cell_list.append(new_cell)
            cell_list[-1].name = key
    i = 0
    final_lines_with_no_parents = []
    while len(list_sub_cell) > 0:
        is_collied = False
        for cell in cell_list:
            if len(list_sub_cell) == 0:
                break
            if cell.name.split('_')[0] == list_sub_cell[i].name.split('_')[0] and cell.name.split('_')[1] == list_sub_cell[i].name.split('_')[1]:
                cell.sub_lines.append(list_sub_cell.pop(i))
                cell.sub_lines[-1].parent = cell
                is_collied = True
        if len(list_sub_cell) == 0:
            break
        if not is_collied:
            final_lines_with_no_parents.append(list_sub_cell.pop(i))
    cell_list.extend(final_lines_with_no_parents)
    return cell_list


class Edge():

    def __init__(self, start, end, label):
        self.start = start
        self.end = end
        self.label = label


class Column(object):

    def __init__(self, cell_list):
        self.cell_list = cell_list
        self.x = min([c.x for c in cell_list])
        self.y = min([c.y for c in cell_list])
        self.w = cell_list[0].w
        self.h = sum([c.h for c in cell_list])


class Row(object):

    def __init__(self, cell_list):
        self.cell_list = cell_list
        self.x = min([c.x for c in cell_list])
        self.y = min([c.y for c in cell_list])
        self.h = cell_list[0].h
        self.w = sum([c.w for c in cell_list])


class Graph():

    edge_labels = [
        'lr',
        'rl',
        'tb',
        'bt',
#        'child',
#        'parent'
    ]

    def __init__(self, json_dict, doc_img):
        self.doc_img = doc_img
        self.org_items = get_cell_from_cell_dict(
            json_dict, doc_img)

        self.table_cells = [
            item for item in self.org_items if not item.is_sub]
        self.text_lines = []
        for item in self.org_items:
            self.text_lines.extend(item.get_real_sub_lines())
        self._detect_row()
        self._detect_column()

        self.nodes = self.rows + self.cols + self.table_cells + self.text_lines
        '''
        print([c.name for c in self.table_cells])
        print([c.name for c in self.text_lines])
        print('---------------------------------------')
        '''
        self.edges = []
        self.build_edges()
        self._get_adj_matrix()

    def build_edges(self):
        for cell_list in (self.text_lines, self.table_cells):
            # 1. left-right
            cell_list_top_down = sorted(cell_list, key=lambda cell: cell.y)
            cell_list_left_right = sorted(cell_list, key=lambda cell: cell.x)
            # 1.1 Check this cell with every cell to the right of it
            # TODO: More effective iteration algo e.g: cached collisions matrix
            self._build_left_right_edges(cell_list_top_down)
            # 2. top-down
            self._build_top_down_edges(cell_list_left_right)

        #self._build_child_parent_edges()

    def _build_left_right_edges(self, cell_list_top_down):
        for cell in cell_list_top_down:
            cell_collide = [other_cell
                            for other_cell in cell_list_top_down
                            if other_cell.x >= cell.x and
                            check_intersect_horizontal_proj(
                                cell.get_bbox(), other_cell.get_bbox()
                            ) and cell != other_cell]
            cell_collide = [other_cell
                            for other_cell in cell_collide
                            if get_intersect_range_horizontal_proj(
                                cell.get_bbox(), other_cell.get_bbox()
                            ) > min(cell.h, other_cell.h)*0.6]

            for other_cell in cell_collide:

                if cell.is_left_of(other_cell, cell_collide
                                   ) and other_cell not in cell.rights:
                    self.edges.append(
                        Edge(cell, other_cell, self.edge_labels.index('lr')))
                    self.edges.append(
                        Edge(other_cell, cell, self.edge_labels.index('rl')))
                    cell.rights.append(other_cell)
                    other_cell.lefts.append(cell)

        '''
        def get_rights(cell):
            ret = [cell]
            if len(cell.rights) == 0:
                return ret
            for r in cell.rights:
                ret.extend(get_rights(r))
            return list(set(ret))

        # extend the connection
        for cell in cell_list_top_down:
            if len(cell.lefts) > 0:
                continue
            # get list of right cells
            rights = get_rights(cell)
            for r in rights:
                if r in cell.rights or r == cell:
                    continue
                if not get_intersect_range_horizontal_proj(cell.get_bbox(), r.get_bbox()) > min(cell.h, r.h) * 0.3:
                    continue
                self.edges.append(
                    Edge(cell, r, self.edge_labels.index('lr')))
                self.edges.append(
                    Edge(r, cell, self.edge_labels.index('rl')))
                cell.rights.append(r)
                r.lefts.append(cell)
        '''

    def _build_top_down_edges(self, cell_list_left_right):
        for cell in cell_list_left_right:
            cell_collide = [other_cell
                            for other_cell in cell_list_left_right
                            if (other_cell.y > cell.y + cell.h)*0.8 and
                            check_intersect_vertical_proj(
                                cell.get_bbox(), other_cell.get_bbox()
                            ) and cell != other_cell]
            for other_cell in cell_collide:
                if cell.is_top_of(other_cell, cell_collide
                                  ) and other_cell not in cell.bottoms:
                    self.edges.append(
                        Edge(cell, other_cell, self.edge_labels.index('tb')))
                    self.edges.append(
                        Edge(other_cell, cell, self.edge_labels.index('bt')))
                    cell.bottoms.append(other_cell)
                    other_cell.tops.append(cell)
        '''
        def get_bottoms(cell):
            ret = [cell]
            if len(cell.bottoms) == 0:
                return ret
            print(cell.name, [c.name for c in cell.bottoms])
            for b in cell.bottoms:
                ret.extend(get_bottoms(b))
            return list(set(ret))

        # extend the connection
        for cell in cell_list_left_right:
            # get list of right cells
            bottoms = get_bottoms(cell)
            print(cell, len(bottoms), '--------------------------')
            for b in bottoms:
                if b in cell.bottoms or b == cell:
                    continue
                if not get_intersect_range_vertical_proj(cell.get_bbox(), b.get_bbox()) > min(cell.w, b.w) * 0.3:
                    continue
                self.edges.append(
                    Edge(cell, b, self.edge_labels.index('tb')))
                self.edges.append(
                    Edge(b, cell, self.edge_labels.index('bt')))
                cell.bottoms.append(b)
                b.tops.append(cell)
        '''

    def _build_child_parent_edges(self):
        for cell in self.text_lines:
            parent = cell.parent
            if not parent:
                continue
            childs = parent.sub_lines
            for ch in childs:
                self.edges.append(
                    Edge(ch, parent, self.edge_labels.index('parent')))
                self.edges.append(
                    Edge(parent, ch, self.edge_labels.index('child')))

        for row in self.rows:
            for ch in row.cell_list:
                self.edges.append(
                    Edge(ch, row, self.edge_labels.index('parent')))
                self.edges.append(
                    Edge(row, ch, self.edge_labels.index('child')))

        for col in self.cols:
            for ch in col.cell_list:
                self.edges.append(
                    Edge(ch, col, self.edge_labels.index('parent')))
                self.edges.append(
                    Edge(col, ch, self.edge_labels.index('child')))

    def _detect_column(self):
        self.cols = []
        used_cells = []
        for cell in self.table_cells:
            aligns = []
            if cell in used_cells:
                continue
            aligns.append(cell)
            p_margin = cell.w / 4
            w_margin = cell.w / 6

            for o_cell in self.table_cells:
                if o_cell in used_cells:
                    continue
                if o_cell == cell:
                    continue

                if abs(o_cell.x - cell.x) <= p_margin and abs(o_cell.w - cell.w) <= w_margin:
                    aligns.append(o_cell)
            used_cells.extend(aligns)
            if len(aligns) > 1:
                new_col = Column(aligns)
                for c in aligns:
                    c.col = new_col
                self.cols.append(new_col)

    def _detect_row(self):
        self.rows = []
        used_cells = []
        for cell in self.table_cells:
            aligns = []
            if cell in used_cells:
                continue
            aligns.append(cell)
            p_margin = cell.h / 2
            h_margin = cell.h / 4

            for o_cell in self.table_cells:
                if o_cell in used_cells:
                    continue
                if o_cell == cell:
                    continue

                if abs(o_cell.y - cell.y) <= p_margin and abs(o_cell.h - cell.h) <= h_margin:
                    aligns.append(o_cell)
            used_cells.extend(aligns)
            if len(aligns) > 1:
                new_row = Row(aligns)
                for c in aligns:
                    c.row = new_row
                self.rows.append(new_row)

    def _get_adj_matrix(self):
        adj = np.zeros((len(self.nodes), len(
            self.edge_labels), len(self.nodes)))
        for edge in self.edges:
            start = self.nodes.index(edge.start)
            end = self.nodes.index(edge.end)
            adj[start, edge.label, end] = 1

        self.adj = adj
