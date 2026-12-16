#!/usr/bin/env python

"""Plugin for execution with serverSHARK."""

import os
import sys
import logging
import timeit
import copy

from gpulabelshark.core import GpuLabelSHARK

from mongoengine import connect, DoesNotExist
from pycoshark.mongomodels import Issue, Project
from pycoshark.utils import create_mongodb_uri_string
from pycoshark.utils import get_base_argparser

def remove_index(cls):
    tmp = copy.deepcopy(cls._meta)
    if 'indexes' in tmp.keys():
        del tmp['indexes']
    del tmp['index_specs']
    tmp['index_specs'] = None
    return tmp


Issue._meta = remove_index(Issue)


# set up logging, we log everything to stdout except for errors which go to stderr
# this is then picked up by serverSHARK
log = logging.getLogger('gpuLabelSHARK')
log.setLevel(logging.INFO)
i = logging.StreamHandler(sys.stdout)
e = logging.StreamHandler(sys.stderr)

i.setLevel(logging.INFO)
e.setLevel(logging.ERROR)

log.addHandler(i)
log.addHandler(e)


def main(args):
    # timing
    start = timeit.default_timer()

    if args.log_level and hasattr(logging, args.log_level):
        log.setLevel(getattr(logging, args.log_level))

    uri = create_mongodb_uri_string(args.db_user, args.db_password, args.db_hostname, args.db_port,
                                    args.db_authentication, args.ssl)
    connect(args.db_database, host=uri)

    # Get the id of the project for which the code entities shall be merged
    try:
        project_id = Project.objects(name=args.project_name).get().id
    except DoesNotExist:
        log.error('Project %s not found!' % args.project_name)
        sys.exit(1)

    # import every approach defined or all
    if args.approaches == 'all':
        # just list every module in the package and import it
        basepath = os.path.dirname(os.path.abspath(__file__))
        for app in os.listdir(os.path.join(basepath, 'approaches/')):
            if app.endswith('.py') and app != '__init__.py':
                __import__('gpulabelshark.approaches.{}'.format(app[:-3]))
    else:
        # if we have a list of approaches import only those
        for app in args.approaches.split(','):
            __import__('gpulabelshark.approaches.{}'.format(app))

    # add specific configs
    gpulabelshark = GpuLabelSHARK()
    gpulabelshark.run_batch_inference(project_id)

    end = timeit.default_timer() - start
    log.info("Finished issue annotation in {:.5f}s".format(end))


if __name__ == '__main__':
    parser = get_base_argparser('Analyze the given URI. An URI should be a GIT Repository address.', '1.0.0')
    parser.add_argument('-n', '--project-name', help='Name of the project.', required=True)
    parser.add_argument('-ap', '--approaches',
                        help='Comma separated list of python module names that implement approaches or all for every approach.',
                        required=False, default='all')
    parser.add_argument('-ll', '--log_level', help='Log Level for stdout INFO or DEBUG.', required=False,
                        default='INFO')
    main(parser.parse_args())
