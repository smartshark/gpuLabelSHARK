#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""The core module contains the abstract base class for labeling approaches
and the GpuLabelSHARK class which provides the rough plugin structure for approaches.
"""

import abc
import logging


class BaseLabelApproach(metaclass=abc.ABCMeta):
    """Abstract base class for labeling approaches."""

    @abc.abstractmethod
    def run_batch_inference(self, project_id):
        pass


class GpuLabelSHARK(object):
    """GpuLabelSHARK plugin structure.

    This class calls every registered labeling approach plugin.
    """
    approaches = []

    def __init__(self):
        self._log = logging.getLogger(self.__class__.__name__)

    def run_batch_inference(self, project_id):
        for app in self.approaches:
            app_name = app.__module__.replace('gpulabelshark.approaches.', '')
            self._log.debug('running {} for project {}'.format(app_name, project_id))
            try:
                app.run_batch_inference(project_id)
            except Exception as e:
                self._log.exception('error running {} for project {}'.format(app_name, project_id))

    @classmethod
    def approach(cls, approach):
        """Registers an approach with GpuLabelSHARK.

        Should be used with the @GpuLabelSHARK.approach decorator on the class implementing the approach.
        """

        if approach not in cls.approaches:
            if not issubclass(approach, BaseLabelApproach):
                raise Exception('approach: {} not of type BaseLabelApproach'.format(approach))
            cls.approaches.append(approach())
            return approach
