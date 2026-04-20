from dataset import get_dataloaders

if __name__ == '__main__':
    print('Loading dataloaders...')
    train_loader, test_loader, num_tab, num_cls = get_dataloaders()
    print('Num tabular features:', num_tab)
    print('Num classes:', num_cls)
    b = next(iter(train_loader))
    images, tabs, labels = b
    print('Batch shapes -> images:', images.shape, 'tabs:', tabs.shape, 'labels:', labels.shape)
    print('Done')
