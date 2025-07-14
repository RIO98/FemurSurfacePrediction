import multiprocessing as mp
import multiprocessing.pool as mpp
import sys

from tqdm import tqdm


def multiprocess_agent(func, args_list, n_workers=mp.cpu_count() - 1, initializer=None, initargs=(), msg='Processing',
                       show_progress=False):
    if not isinstance(initargs, (list, tuple)):
        initargs = tuple([initargs])

    minor_version = sys.version.split('.')[1]

    with mp.Pool(n_workers, initializer=initializer, initargs=initargs) as p:
        if show_progress and minor_version >= '8':
            out = []
            for result in tqdm(p.istarmap(func, args_list), total=len(args_list),
                               desc=f"{msg}, n_workers: {n_workers}"):
                out.append(result)
        else:
            out = p.starmap(func, args_list)

    return out


def istarmap(self, func, iterable, chunksize=1):
    """
    https://stackoverflow.com/questions/57354700/starmap-combined-with-tqdm, Darkonaut
    starmap-version of imap
    """
    self._check_running()
    if chunksize < 1:
        raise ValueError(
            "Chunksize must be 1+, not {0:n}".format(
                chunksize))

    task_batches = mpp.Pool._get_tasks(func, iterable, chunksize)
    result = mpp.IMapIterator(self)
    self._taskqueue.put(
        (
            self._guarded_task_generation(result._job,
                                          mpp.starmapstar,
                                          task_batches),
            result._set_length
        ))
    return (item for chunk in result for item in chunk)


mpp.Pool.istarmap = istarmap
