import torch
from mlpj.pusht.act_training import valid_act_losses


def test_batch_loss_uses_only_valid_action_elements():
    target = torch.zeros(2, 50, 14)
    pred = torch.ones_like(target)
    mask = torch.ones(2, 50, dtype=torch.bool)
    mask[0, :50] = False
    mask[1, :1] = False
    pred[1, :1] = 3
    pred[1, 1:] = 999
    upstream_l1 = ((pred-target).abs() * (~mask[..., None])).mean()
    result = valid_act_losses({'l1': upstream_l1, 'kl': torch.tensor(2.)}, mask, 10)
    torch.testing.assert_close(result['l1'], torch.tensor(53/51))
    torch.testing.assert_close(result['loss'], torch.tensor(53/51+20))
