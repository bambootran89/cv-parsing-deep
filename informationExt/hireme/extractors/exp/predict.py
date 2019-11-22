from hireme.extractors.exp.custom_config import get_params
import os
from hireme.extractors.exp.tag_model import TaggerModel
from hireme.preprocessing_data.ner_data import parsing_to_predict


def get_info_slot(model, input, params):
    sentence, _ = parsing_to_predict(input, params['sequence_lengths'])
    output = set()
    for s in model.predict(sentence, params):
        output.update(s)
    return output


if __name__ == '__main__':
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('exp', 'models')))),
    })

    model = TaggerModel(params)
    print()
    inputs = [[ 'EMPLOYMENT HISTORY',
            'Web Applications Software Engineer at FPT Software, HaNoi',
            'April 2018 – Present',
            'Web Applications Software Engineer at 7GMT Joint Stock Company, HaNoi',
            'July 2017 – April 2018',
            '- Build the new websites and manage the websites for the company.',
            'PROJECTS',
            'V-Zoom',
            'Write a symple JS library for image zooming.',
            'Link: https://www.npmjs.com/package/v-zoom',
            'Chrome Extension, FPT Software',
            'April 2018 – May 2018',
            'Create Chrome extensions for the purpose of extending the functionality for Fsoft internal',
            'management tool.',
            'NTTCom Chat Bot, FPT Software',
            'August 2018 – October 2018',
            'Develop 3 landing pages with 3 design pattern for NTTCom',
            'Integrate GeneSys Chat widget and Cotoha Chat bot',
            'Customize a lot of UI & Animations',
            'HTML5/CSS3',
            'Javascript (Jquery)',
            'Singtel, FPT Software',
            'July 2018 – September 2018',
            'IoT and Blockchain Web Aplication',
            'Akacoola, FPT Software',
            'November 2018 – December 2018',
            'Develop landing page & UI mobile for end user to control their air conditioner via IoT device',
            'and AI',
            'Reactjs',
            'Build Travel websites for 7GMT Joint Stock Company.',
            'Role:',
            'Create Wordpress theme and Deploy project',
            'https://www.lapintacruise.com/',
            'https://saigonfreedaytours.com/',
            'http://saigonfreetourguides.com/'],
              ['WORK EXPERIENCE',
            'NIHON SELF-MEDICAL VIETNAM CO., LTD',
            '07/2018 - 05/2019',
            'SALES EXECUTIVE',
            'As a representative of Japan Self Medical, sell products for Vietnamese customers:',
            '- Gather customers',
            '- Operate & manage showroom',
            '- Directly present & promote product to the customers',
            '- Follow up customers, answer phone calls & handle mails from them',
            '- Prepare documents & other tasks required',
            'SKN TRADING IMPORT-EXPORT SOLE CO., LTD',
            '01/2018 - 06/2018',
            'INTERN - SALES SUPPORT',
            '- Contact suppliers to place orders, negotiate products, price, quantity, term, payment, etc.',
            '- Contact forwarders to handle shipment.',
            '- Search required goods and suppliers, prepare bid documents.',
            'UK OVERSEAS STUDY FAIR 2017 - ISC UKEAS',
            'COLLABORATOR',
            '- Stand Assistant & Brand Ambassador for Queen Uni Belfast University',
            '+ SA: Directly support interpretation at the fair.',
            '+ BA: Promote the image of Queen and the fair via online social network.',
            'VOLUNTEERING TOURISM ORGANIZATION (VTO)',
            '06/2016 - 06/2017',
            'VOLUNTEER',
            '- Chat and make tour plan for foreigners via Couchsurfing.',
            '- Directly take them around famous places in Hanoi such as: Hoan Kiem Lake, Ho Chi Minh',
            'Mausoleum, Temple of Literature,...',],
              ['EXPERIENCE RECORD',
            '1) From 12/2014 – present: Have been working at Viettel IDC as System Admin.',
            'Join to VDI Project (Virtual Desktop Infrastructure): manage system and support user.',
            'Manage and optimize NMS (Network Monitor System) of DC, Proxy, Active',
            'Directory, Mysql DB, Oracle DB, Firewall.',
            'Optimize and ensure security for all system: web server (public and private), apply',
            'security Policies',
            'Building and manage Network Security Analytic System by PHP as System Admin.',
            'Use some deployment automation tool for some regular services: Ansible, Puppet',
            '2) From 02/2013 – 11/2014 : Have worked at VDC Online (VNPT Corporation) as',
            'System Admin.',
            'Support to customers: configure, maintain, install server about all services (include:',
            'RAID, database, web server, HA, loadbalancing, …) (DELL, HP, Supermicro… )',
            'Building Monitor Management System by PHP, Javascript, Jquery ajax, Json, Soap',
            'Wsdl, Css, Html … Knowledge about framework CodeIgniter.… .Send alert to mail',
            'and sms to mobile. (Project corporation VNPT level)',
            'Building register domain module for WHMCS use PHP (smarty, soap wsdl, ….)',
            '(Project company VDC level)',
            'Build, manage, optimize all Systems of Games(mobile game, web game. Client game):',
            'web server, process server, database srv, switch core and access,..',
            'Manage Cloud System on Vmware Infrastructure, Server Physical, HP SAN in FPT',
            'and VDC DC.',
            '3) From 11/2010 – 01/2013 : Have worked at “Vietnam Comunication Corpration”',
            '(VCCorp) as System Admin',
            'Write plugins of Nagios by Shell,Python to monitor the services .Send alert to mail and',
            'sms to mobile.'
            'Write many script automatic insert, update log user tracking database Mysql, Sql',
            'Server,…',
            'Write init.d script for startup service.',
            'Building monitor system include over 200 host (server) use Nagios, Ganglia. Setup,',
            'tuning Apache-Nginx-Php . HA, Loadbalancing for web server, mysql use Keepalived,',
            'DRBD (data syncing), Memcached, HA Proxy, LVS.',
            'High Availability for Redis(Nosql, Mysql) use Pacemaker (require: rewrite file init.d',
            'for redis, run on many port)',
            'Backup, replicate, tunning performance MySQL. Use Zmanda for mysql backup and',
            'research mysql cluster.',
            'Building send mail server use postfix. Rate to not spam 70-80%.',
            'Manage Ldap, Redmine (a project management web application)',
            'Manage Vmware Esxi by Vcenter, Xen Server..',
            'Setup, config SQL Server, Web Server IIS, Active Directory on Window server.',
            'Setup tuning, HA for Mongo DB.',
            'Setup, config, HA, backup, restore Oracle DB.',
            'Setup, tuning Apache Tomcat, jboss,… for web application write by Java.',
            'Buildi Object Storage System: GlusterFS, Ceph, …',
            'Ensure the Performance of Network System in compahy.',
            'Monitoring and solve all problem about Network: switch, router,….',
            'CAREER RELATED TECHNOLOGY',
            'Linux:',
            'LVS , HA proxy,']
              ]
    for input in inputs:
        print(get_info_slot(model, input, params))

