
import os
import numpy as np
import argparse
from argparse import ArgumentParser
from sklearn.decomposition import PCA
from phate import PHATE
from prettytable import PrettyTable
from relso.nn.models import relso1
import wandb
from pytorch_lightning.loggers import WandbLogger
import datetime


import torch

# import relso.grad.models as hmodels
import relso.data as hdata

from relso.optim import utils, optim_algs
from relso.utils import eval_utils

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = 'cpu'
print('Using device:', device)
print()

def count_parameters(model: torch.nn.Module) -> None:
    """
    Print the number of trainable parameters in a model in a pretty table.

    Args:
        model (torch.nn.Module): The model to inspect.
    """
    table = PrettyTable(["Module", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        table.add_row([name, params])
        total_params += params
    print(table)
    print(f"Total Trainable Params: {total_params}")

def str2bool(v):
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')



if __name__ == '__main__':

    parser = ArgumentParser(add_help=True)

    # required arguments
    parser.add_argument('--model', required=True, type=str)
    parser.add_argument('--dataset', required=True, type=str)
    parser.add_argument('--weights', required=True, type=str)
    parser.add_argument('--project_name', default='relso-eval', type=str)
    parser.add_argument('--alpha', required=False, type=float)
    parser.add_argument('--e2e_train', default=False, type=str2bool)


    cl_args = parser.parse_args()

    # logging
    now = datetime.datetime.now()
    date_suffix = now.strftime("%Y-%m-%d-%H-%M-%S")
    save_dir = f'end2end_logs/{cl_args.model}_{cl_args.dataset}_{cl_args.alpha}'  
    if cl_args.e2e_train:
        save_dir += '_e2e/'
    else:
        save_dir += '/'

    wandb_logger = WandbLogger(name=f'run_{cl_args.model}_{cl_args.dataset}',
                                project=cl_args.project_name,
                                log_model=False,
                                save_dir=save_dir,
                                offline=True)

    wandb_logger.log_hyperparams(cl_args.__dict__)
    wandb_logger.experiment.log({"logging timestamp":date_suffix})

    # load model
    with torch.serialization.safe_globals([argparse.Namespace]):
        model = relso1.load_from_checkpoint(cl_args.weights, weights_only=False).to(device)
        model = model.eval()
        count_parameters(model)
        print("Model's device: ", model.device)

    # model.alpha = 1.0
    wandb_logger.experiment.log({"alpha_val":model.alpha})
    wandb_logger.experiment.log({"latent_dim":model.latent_dim})
    wandb_logger.experiment.log({"hidden_dim":model.hidden_dim})

    # load dataset
    proto_data = hdata.str2data(cl_args.dataset)
    data = proto_data(dataset=cl_args.dataset,
                      task='recon',
                      batch_size=16
                      )
    model.seq_len = data.seq_len
    *_, train_targs = data.train_split.tensors
    train_targs = train_targs.numpy()


    # if alpha_val = 0, train prediction head
    if model.alpha == 0:
        model, trainer = utils.train_prediction_head(
                                            model=model,
                                            data=data,
                                            wandb_logger=wandb_logger,
                                            e2e_train=cl_args.e2e_train
        )

        trainer.save_checkpoint(save_dir + 'model_state.ckpt')

    # get model evaluations
    # get prediction evaluations
    
    print("performing model evaluations")

    train_seq, _, train_targs = data.train_split.tensors
    valid_seq, _, valid_targs = data.valid_split.tensors
    test_seq, _, test_targs = data.test_split.tensors

    train_seq = train_seq[:100]
    train_targs = train_targs[:100]

    valid_seq = valid_seq[:100]
    valid_targs = valid_targs[:100]

    test_seq = test_seq[:100]
    test_targs = test_targs[:100]

    train_n = train_seq.shape[0]
    valid_n = valid_seq.shape[0]
    test_n = test_seq.shape[0]

    print("performing model forward pass")
    model.eval()
    with torch.no_grad():
        # train_outputs, train_embed = model(train_seq.to(device))
        valid_outputs, valid_embed = model(valid_seq.to(device))
        test_outputs, test_embed = model(test_seq.to(device))

    print("finished model forward pass")

    # train_embed = train_embed.reshape(train_n, -1).numpy()
    valid_embed = valid_embed.detach().cpu().reshape(valid_n, -1).numpy()
    test_embed = test_embed.detach().cpu().reshape(test_n, -1).numpy()

    valid_outputs = valid_outputs[1].detach().cpu()
    test_outputs = test_outputs[1].detach().cpu()

    targets_list = [valid_targs, test_targs]
    # train_seq, _, _ = data.train_split.tensors

    recon_targ_list = [valid_seq, test_seq]
    embed_list = [valid_embed, test_embed]
    predictions_list = [valid_outputs, test_outputs]
    print(predictions_list)
    # predictions_list[0] = predictions_list[0].detach().cpu().tolist()
    # recon_list = [valid_outputs, test_outputs]
    # print(recon_list)
    # seqd_list = [data.valid_split_seqd, data.test_split_seqd]


    # eval_utils.get_all_smoothness_values(targets_list=targets_list,
    #                                     seqd_list = seqd_list,
    #                                     embeddings_list=embed_list,
    #                                     wandb_logger=wandb_logger)


    eval_utils.get_all_fitness_pred_metrics(targets_list=targets_list,
                                            predictions_list=predictions_list,
                                            wandb_logger=wandb_logger)

    # eval_utils.get_all_recon_pred_metrics(targets_list=recon_targ_list,
    #                                     predictions_list=recon_list,
    #                                     wandb_logger=wandb_logger)
    #

    