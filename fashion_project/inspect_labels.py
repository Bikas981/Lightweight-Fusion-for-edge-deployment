from dataset import _load_and_prepare

if __name__ == '__main__':
    paths, X_tab, y, num_tab, num_cls = _load_and_prepare()
    import numpy as np
    print('num_tab:', num_tab, 'num_cls:', num_cls)
    print('unique labels:', np.unique(y))
    print('max label:', np.max(y))
    print('dtype:', y.dtype)
