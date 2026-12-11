import numpy as np
import pytest
import tifffile
import torch

from segmentation_suite.models import unet
from segmentation_suite.workers import train_worker


def test_stop_saves_completed_batches_and_rejects_finished_epoch_target(tmp_path, monkeypatch):
    images = tmp_path / 'images'
    masks = tmp_path / 'masks'
    images.mkdir()
    masks.mkdir()
    tifffile.imwrite(images / 'slice0000_cap1.tif', np.arange(256, dtype=np.uint8).reshape(16, 16))
    tifffile.imwrite(masks / 'slice0000_cap1.tif', np.ones((16, 16), dtype=np.uint8))

    monkeypatch.setattr(unet, 'get_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(unet, 'get_model_class', lambda _: lambda n_channels, n_classes: torch.nn.Conv2d(n_channels, n_classes, 1))
    monkeypatch.setattr(train_worker.NucleiPatchDataset, '__len__', lambda _: 2)
    loader = train_worker.DataLoader

    def synchronous_loader(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False)
        return loader(*args, **kwargs)

    monkeypatch.setattr(train_worker, 'DataLoader', synchronous_loader)
    checkpoint = tmp_path / 'checkpoint.pth'
    model = torch.nn.Conv2d(1, 1, 1)
    before = model.state_dict()
    torch.save({'model_state': before, 'epoch': 0, 'tile_size': 16}, checkpoint)
    config = {
        'architecture': 'unet_deep_dice_v2', 'tile_size': 16, 'batch_size': 1,
        'num_epochs': 2, 'train_images': str(images), 'train_masks': str(masks),
        'checkpoint_path': str(checkpoint), 'resume_checkpoint': str(checkpoint),
    }
    finished = []
    worker = train_worker.TrainWorker(config)
    worker.loss_updated.connect(lambda *_: worker.stop())
    worker.finished.connect(lambda *args: finished.append(args))
    worker.run()
    assert finished == [(True, str(checkpoint))]
    assert worker.checkpoint_saved
    partial = torch.load(checkpoint, weights_only=True)
    assert partial['epoch'] == 0
    assert not torch.equal(partial['model_state']['bias'], before['bias'])

    saved = checkpoint.read_bytes()
    worker = train_worker.TrainWorker({**config, 'num_epochs': 1})
    worker.finished.connect(lambda *args: finished.append(args))
    worker.run()
    assert not finished[-1][0] and 'Increase the epoch target' in finished[-1][1]
    assert checkpoint.read_bytes() == saved


def test_failed_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint.pth'
    checkpoint.write_bytes(b'previous checkpoint')

    def interrupted_write(state, staging):
        staging.write_bytes(b'incomplete checkpoint')
        raise OSError('interrupted')

    monkeypatch.setattr(torch, 'save', interrupted_write)
    with pytest.raises(OSError, match='interrupted'):
        train_worker.save_checkpoint_atomically(checkpoint, {})
    assert checkpoint.read_bytes() == b'previous checkpoint'
    assert list(tmp_path.iterdir()) == [checkpoint]
