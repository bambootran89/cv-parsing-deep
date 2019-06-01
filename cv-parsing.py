#!/usr/bin/env python
# coding: utf-8

# In[122]:


import os 
import xml.etree.ElementTree as ET
import json
from functools import cmp_to_key
import re
import numpy as np

def charactor_level_parsing(tree):
    state = -1
    pre_state = -1
    #0 for page, 1 for textbox, 2 for textline, 3 for text
    page = []
    textbox = []
    textline = []
    text = []

    for elem in tree.iter():
        if elem.tag == 'text':
            pre_state = state
            state = 3
            if elem.text is not None:
                text.append(elem.text)
        if elem.tag == 'textline':
            pre_state=state
            state = 2
            if pre_state>state:
                textline.append((line_location, "".join(text) ))
                text = []
            line_location = elem.attrib['bbox']
        if elem.tag == 'textbox':
            pre_state=state
            state = 1
            if pre_state>state:
                textline.append((line_location,"".join(text)))
                textbox.append((box_location,textline))
                textline = []
                text = []
            box_location = elem.attrib['bbox']
        if elem.tag == 'page':

            pre_state=state
            state = 0
            if pre_state>state:
                page.append(textbox)
                textbox=[]
                textline = []
                text=[]
                pre_state = -1

    if len(textbox)>0:
        page.append(textbox)
        
    return page


# In[123]:


def __cmp_func(a,b):
    a = [float(i) for i in a[0].split(",")]
    b = [float(i) for i in b[0].split(",")]
    x_a,y_a  = a[0],a[-1]
    x_b,y_b  = b[0],b[-1]
    
    a,b  = (-y_a,x_a),(-y_b,x_b)
    
    if abs(y_a-y_b) < 15:
        a,b  = (x_a,-y_a),(x_b,-y_b)
    else:
        a,b = (-y_a,x_a),(-y_b,x_b)
    if a < b:
        return -1
    elif a > b:
        return 1
    else:
        return 0
    
def is_left_group(a):
    a = [float(i) for i in a[0].split(",")]
    x_a,y_a   = a[0],a[-1]
    xx_a,yy_a = a[-2],a[1]
    if xx_a - x_a < 200 and x_a < 60:
        return True
    else:
        return False

def find_location(page,topic):
    flat_page = [p[1] for p in page]
    import re
    import numpy as np
    flat_page = np.sum(np.array(flat_page))
    
    for info_tuple in flat_page:
        if re.search(topic.lower(),info_tuple[1].lower()):
            return [float(i) for i in info_tuple[0].split(",")] 
    return None
def find_skills_location(page):
    return find_location(page,"skill")

def is_ver_form(page,skills_location):
    flat_page = [p[1] for p in page]
    import re
    import numpy as np
    flat_page = np.sum(np.array(flat_page))
    
    for info_tuple in flat_page:
        a = [float(i) for i in info_tuple[0].split(",")]
        x_a,y_a   = a[0],a[-1]
        xx_a,yy_a = a[-2],a[1]
        if (abs(skills_location[0]-x_a) < 30) and ((skills_location[1] - y_a)>0) and ((skills_location[1] - y_a)<50) :
            return True
    return False

def ver_form(page,skill_location):
    def x_distance(a,b):
        return abs(a[0]-b[2])
    keywords = {'Experience':None,'Skills':None,'Education':None,'Awards':None,'Hobbies':None}
    for top in keywords:
        keywords[top] = find_location(page,top)
    max_pair = [-1,"",""]
    for a in keywords:
        for b in keywords:
            if keywords[a] and keywords[b]:
                if x_distance(keywords[a],keywords[b])> max_pair[0]:
                    max_pair[0]= x_distance(keywords[a],keywords[b])
                    max_pair[1] = a
                    max_pair[2] = b
    
    if max_pair[0]>400:
        
        #three groups
        def is_check_side(group, max_pair):
            a = keywords[max_pair[1]]
            b = keywords[max_pair[2]]
            location = [float(i) for i in group[0].split(",")]
            
            import re
            if (a[0] - location[0])>-10 and (a[0] - location[0]) <30:
                return 1
            elif (b[0] - location[0])>-10 and (b[0] - location[0]) <30:
                return -1
            else:
                return 0
            
        sorted_group = sorted(page, key = cmp_to_key(__cmp_func))
        
        group1 = []
        group2 = []
        group3 = []
        
        for group in sorted_group:
            v = is_check_side(group, max_pair)
            if v == 1:
                group1.append(group)
            elif v == -1:
                group2.append(group)
            else:
                group3.append(group)
        
        group1 = sorted(group1, key = cmp_to_key(__cmp_func))
        group2 = sorted(group2, key = cmp_to_key(__cmp_func))
        group3 = sorted(group3, key = cmp_to_key(__cmp_func))
        
        flat_group1 = [p[1] for p in group1]
        flat_group1 = sorted(np.sum(np.array(flat_group1)), key = cmp_to_key(__cmp_func))
        flat_group2 = [p[1] for p in group2]
        flat_group2 = sorted(np.sum(np.array(flat_group2)), key = cmp_to_key(__cmp_func))
        flat_group3 = [p[1] for p in group3]
        flat_group3 = sorted(np.sum(np.array(flat_group3)), key = cmp_to_key(__cmp_func))
        
        # check group1 and group2
        
        def len_group(group):
            location = [float(i) for i in group[0].split(",")]
            return abs(location[0] - location[2])
        len_max = -1
        for g in group1 + group2:
            if len_group(g) > len_max:
                len_max = len_group(g)
        if len_max> 165:
            return (group1+group2+group3, flat_group1+flat_group2+flat_group3)
        print("pass")
    
    
    #two group
    def is_same_skill_side(a, skill_location):
        a = [float(i) for i in a[0].split(",")] 
        import re
        if (skill_location[0] - a[0])>-10 and (skill_location[0] - a[0]) <30:
            return True
        else:
            return False
    sorted_group = sorted(page, key = cmp_to_key(__cmp_func))
    group_same_skill_side = []
    group_not_same_skill_side = []
    for group in sorted_group:
        if is_same_skill_side(group,skill_location):
            group_same_skill_side.append(group)
        else:
            group_not_same_skill_side.append(group)
            
    def fine_tune(list_a,list_b ):
        x_locs_a = [[float(i) for i in a[0].split(",")][0] for a in list_a]
        x_locs_b = [[float(i) for i in b[0].split(",")][0] for b in list_b]
        
        r_list_a = []
        r_list_b = []
        threshold = 100
        for a in list_a:
            x = [float(i) for i in a[0].split(",")][0]
            
            if abs(x-min(x_locs_a)) > threshold:
                r_list_b.append(a)
            else:
                r_list_a.append(a)
    
        for b in list_b:
            x = [float(i) for i in b[0].split(",")][0]
            if abs(x-min(x_locs_b)) > threshold*3:
               
                r_list_a.append(b)
            else:
                r_list_b.append(b)
                
        
        return r_list_a,r_list_b
    
    
    group_same_skill_side,    group_not_same_skill_side = fine_tune(group_same_skill_side,                                                 group_not_same_skill_side )
    sorted_group_same_skill_side = sorted(group_same_skill_side, key = cmp_to_key(__cmp_func))
    sorted_group_not_same_skill_side = sorted(group_not_same_skill_side, key = cmp_to_key(__cmp_func))
            
    flat_sorted_group_not_same_skill_side = [p[1] for p in sorted_group_not_same_skill_side]
    flat_sorted_group_not_same_skill_side = sorted(np.sum(np.array(flat_sorted_group_not_same_skill_side)), key = cmp_to_key(__cmp_func))
    flat_sorted_group_same_skill_side = [p[1] for p in sorted_group_same_skill_side]
    flat_sorted_group_same_skill_side = sorted(np.sum(np.array(flat_sorted_group_same_skill_side)), key = cmp_to_key(__cmp_func))
    
    return (sorted_group_same_skill_side+sorted_group_not_same_skill_side,           flat_sorted_group_same_skill_side+flat_sorted_group_not_same_skill_side)

def hor_form(page,skill_location):
    sorted_group = sorted(page, key = cmp_to_key(__cmp_func))
    flat_sorted_group = [p[1] for p in sorted_group]
    flat_sorted_group = sorted(np.sum(np.array(flat_sorted_group)), key = cmp_to_key(__cmp_func))
    return (sorted_group,flat_sorted_group)
    

def form(page):
    skill_location = find_skills_location(page)
    if skill_location and is_ver_form(page,skill_location):
        return ver_form(page,skill_location)
    else:
        return hor_form(page,skill_location)


# In[124]:


def get_clean_text(page):
    g_clean_text = []
    for p in page:
        g_clean_text+= form(p)[0]

    line_clean_text = []
    for g in g_clean_text:
        for text in g[1]:
            line_clean_text.append(text[1])
    return line_clean_text

def get_index_block(keywords,line_clean_text):
    
    block_index = {}
    for block in keywords:
        index = None
        for key in keywords[block]:
            for l_index in range(len(line_clean_text)):
                try:
                    found = key.lower().strip() in line_clean_text[l_index].lower().strip()
                    if found:
                        index = l_index
                        break
                except:
                    ""
            if index:       
                block_index[block] = index
                
    return block_index

def get_block(page,keywords):
    line_clean_text = get_clean_text(page)
    block_index = get_index_block(keywords,line_clean_text)
    block_index = list(zip(block_index.keys(),block_index.values()))
    block_index = sorted(block_index,key=lambda x: x[1])
    block = {}
    block['head'] = line_clean_text[:block_index[0][1]]
    
    for i_b in range(len(block_index)):
        start = block_index[i_b][1]
        try:
            end   = block_index[i_b+1][1]
            block[block_index[i_b][0]] =  line_clean_text[start:end]
        except:
            block[block_index[i_b][0]] =  line_clean_text[start:]
        
    return block


# In[127]:


def main(argv):
    keywords = {"contact":["CONTACT"],
                 "lang":['LANGUA'],
                 'hobbies':['Hobbies'],
                 'per_info':['PERSONAL'],
                 'workskill':['Working Skills','Skills'],
                  'personalskill':['Personal Skills'],
                 'aboutme':['About Me'],
                 'education':['Education'],
                 'experience':['Experience'],
                 'awards':['Awards'],
                 'publication':['Publications'],
                 'flowme':['FOLLOW ME'],
                 'objective':['CAREER OBJECTIVE','Interests'],
                 'certiﬁcates':["Certiﬁcates"],
                 'references':['References']
                 }
    inputfile = ''
    outputfile = ''
    try:
        opts, args = getopt.getopt(argv,"hi:o:",["ifile=","ofile="])
    except getopt.GetoptError:
        print ('cv-parsing.py -i <inputfile> -o <outputfile>')
        sys.exit(2)
    for opt, arg in opts:
        if opt == '-h':
            print ('cv-parsing.py -i <inputfile> -o <outputfile>')
            sys.exit()
        elif opt in ("-i", "--ifile"):
            inputfile = arg
        elif opt in ("-o", "--ofile"):
            outputfile = arg
            
    print ('Input file is "', inputfile)
    print ('Output file is "', outputfile)
    
    cmd = 'pdf2txt.py -S -o %s %s' % (inputfile.replace(".pdf",'.xml'),inputfile)
    print (cmd)
    
    os.system(cmd)



    with open(inputfile.replace(".pdf",'.xml')) as f:
        original_response = f.read()

    fixed = original_response.replace('', '')
    tree = ET.fromstring(fixed, ET.XMLParser(encoding='utf-8'))
    page = charactor_level_parsing(tree)
    
    parsed_data = get_block(page, keywords)
    with open(outputfile, 'w') as outfile:
        json.dump(parsed_data, outfile,default=str)


# In[128]:


import sys, getopt
if __name__ == '__main__':
    main(sys.argv[1:])


# In[ ]:




