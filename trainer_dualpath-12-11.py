import os
import shutil
import time

import numpy as np
import torch
import torch.nn.parallel
import torch.utils.data.distributed
from tensorboardX import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from utils.utils import distributed_all_gather

from monai.data import decollate_batch
import numpy as np
import cv2

def f1_score(x, y):
    true_positives = np.sum(np.sum(np.sum(x * y)))
    false_positives = np.sum(np.sum(np.sum(x * (1 - y))))
    false_negatives = np.sum(np.sum(np.sum((1 - x) * y)))

    precision = true_positives / (true_positives + false_positives + 1e-10)
    recall = true_positives / (true_positives + false_negatives + 1e-10)

    f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
    return f1, precision, recall

def hausdorff_distance(x, y):
    def distance(a, b):
        distances = np.sqrt(np.sum(np.logical_xor(a, b) ** 2, axis=-1))
        return np.max(distances)

    distances_x_to_y = np.array([distance(xi, y) for xi in x])
    distances_y_to_x = np.array([distance(yi, x) for yi in y])

    average_hausdorff = np.mean([np.max(distances_x_to_y), np.max(distances_y_to_x)])
    return average_hausdorff

# # 输入（单通道预测图，单通道预测图，评价类型）
# # 注意，预测图与原图保持，通道，大小一致
# # 参考参数（字符串）：iou,dice_coefficient,accuracy,precision,recall,sensitivity,f1,specificity
# def calculate_metrics(predict_image, gt_image, evaluate):
#     # 将图像转换为二进制数组
#     predict_image = np.array(predict_image, dtype=bool)
#     gt_image = np.array(gt_image, dtype=bool)
#
#     # 计算True Positive（TP）
#     tp = np.sum(np.logical_and(predict_image, gt_image))
#
#     # 计算True Negative（TN）
#     tn = np.sum(np.logical_and(np.logical_not(predict_image), np.logical_not(gt_image)))
#
#     # 计算False Positive（FP）
#     fp = np.sum(np.logical_and(predict_image, np.logical_not(gt_image)))
#
#     # 计算False Negative（FN）
#     fn = np.sum(np.logical_and(np.logical_not(predict_image), gt_image))
#
#     # 计算IOU（Intersection over Union）
#     iou = tp / (tp + fn + fp + 1e-7)
#
#     # 计算Dice Coefficient（Dice系数）
#     dice_coefficient = 2 * tp / (2 * tp + fn + fp + 1e-7)
#
#     # 计算Accuracy（准确率）
#     accuracy = (tp + tn) / (tp + fp + tn + fn + 1e-7)
#
#     # 计算precision（精确率）
#     precision = tp / (tp + fp + 1e-7)
#
#     # 计算recall（召回率）
#     recall = tp / (tp + fn + 1e-7)
#
#     # 计算Sensitivity（敏感度）
#     sensitivity = tp / (tp + fn + 1e-7)
#
#     # 计算F1-score
#     f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
#
#     # 计算Specificity（特异度）
#     specificity = tn / (tn + fp + 1e-7)
#
#     if evaluate == "iou":
#         return iou
#
#     if evaluate == "dice_coefficient":
#         return dice_coefficient
#
#     if evaluate == "accuracy":
#         return accuracy
#
#     if evaluate == "precision":
#         return precision
#
#     if evaluate == "recall":
#         return recall
#
#     if evaluate == "sensitivity":
#         return sensitivity
#
#     if evaluate == "f1":
#         return f1
#
#     if evaluate == "specificity":
#         return specificity

def intersection_over_union(x, y):
    intersection = np.sum(np.sum(np.sum(x * y)))
    union = np.sum(np.sum(np.sum((x + y) > 0)))
    iou = intersection / (union + 1e-10)
    return iou

def mean_squared_error(x, y):
    mse = np.mean(np.square(np.logical_xor(x, y)))
    return mse

def dice(x, y):
    intersect = np.sum(np.sum(np.sum(x * y)))
    y_sum = np.sum(np.sum(np.sum(y)))
    if y_sum == 0:
        return 0.0
    x_sum = np.sum(np.sum(np.sum(x)))
    return 2 * intersect / (x_sum + y_sum)


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = np.where(self.count > 0, self.sum / self.count, self.sum)


def train_epoch(model, loader, optimizer, scaler, epoch, loss_func, args):
    model.train()
    # model.val = False######################################################################wingsnet
    start_time = time.time()
    run_loss = AverageMeter()
    run_loss_vessel = AverageMeter()
    run_loss_airway = AverageMeter()
    for idx, batch_data in enumerate(loader):
        if isinstance(batch_data, list):
            data, target, target_airway = batch_data
        else:
            data, target, target_airway = batch_data["image"], batch_data["label"], batch_data["airwaylabel"]
        data, target, target_airway = data.cuda(args.rank), target.cuda(args.rank), target_airway.cuda(args.rank)
        for param in model.parameters():
            param.grad = None
        with autocast(enabled=args.amp):
            # logits1, lgoits2 = model(data)######################################################## wingsnet
            # loss1 = loss_func(logits1, target)# + Tversky_loss(logits1, target)#############################################################
            # loss2 = loss_func(lgoits2, target)# + Tversky_loss(lgoits2, target)#################
            # loss = loss1 + loss2####################################################################

            logits, logits_airway = model(data)

            loss_vessel = loss_func(logits, target)
            loss_airway = loss_func(logits_airway, target_airway)

            loss = loss_vessel + loss_airway

            torch.isnan(param).int().sum() != 0

        if args.amp:
            scaler.scale(loss).backward()
            #torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=10, norm_type=2)#############################################梯度裁剪（vitadapter）
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            #torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=10, norm_type=2)##########################################梯度裁剪（vitadapter）
            optimizer.step()

        if args.distributed:
            loss_list = distributed_all_gather([loss], out_numpy=True, is_valid=idx < loader.sampler.valid_length)
            run_loss.update(
                np.mean(np.mean(np.stack(loss_list, axis=0), axis=0), axis=0), n=args.batch_size * args.world_size
            )
        else:
            run_loss.update(loss.item(), n=args.batch_size)
            run_loss_vessel.update(loss_vessel.item(), n=args.batch_size)
            run_loss_airway.update(loss_airway.item(), n=args.batch_size)
        if args.rank == 0:
            print(
                "Epoch {}/{} {}/{}".format(epoch, args.max_epochs, idx, len(loader)),
                "Total loss: {:.4f}".format(run_loss.avg),
                "Vessel loss: {:.4f}".format(run_loss_vessel.avg),
                "Airway loss: {:.4f}".format(run_loss_airway.avg),
                "time {:.2f}s".format(time.time() - start_time),
            )
        start_time = time.time()
    for param in model.parameters():
        param.grad = None
    return run_loss.avg, run_loss_vessel.avg, run_loss_airway.avg


def val_epoch(model, loader, epoch, acc_func, args, model_inferer=None, post_label=None, post_pred=None):
    model.eval()
    # model.val = True########################################################################################wingsnet
    start_time = time.time()
    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            if isinstance(batch_data, list):
                data, target, target_airway = batch_data
            else:
                data, target, target_airway = batch_data["image"], batch_data["label"], batch_data["airwaylabel"]
            data, target, target_airway = data.cuda(args.rank), target.cuda(args.rank), target_airway.cuda(args.rank)
            with autocast(enabled=args.amp):
                if model_inferer is not None:
                    logits, logits_airway = model_inferer(data)
                else:
                    logits, logits_airway = model(data)

            if not logits.is_cuda:
                target = target.cpu()
                target_airway = target_airway.cpu()

            val_labels_list = decollate_batch(target)
            val_labels_convert = [post_label(val_label_tensor) for val_label_tensor in val_labels_list]
            val_outputs_list = decollate_batch(logits)
            val_output_convert = [post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list]
            acc = acc_func(y_pred=val_output_convert, y=val_labels_convert)

            val_labels_list_airway = decollate_batch(target_airway)
            val_labels_convert_airway = [post_label(val_label_tensor_airway) for val_label_tensor_airway in val_labels_list_airway]
            val_outputs_list_airway = decollate_batch(logits_airway)
            val_output_convert_airway = [post_pred(val_pred_tensor_airway) for val_pred_tensor_airway in val_outputs_list_airway]
            acc_airway = acc_func(y_pred=val_output_convert_airway, y=val_labels_convert_airway)


            # acc = dice(val_output_convert, val_labels_convert)
            acc = acc.cuda(args.rank)
            acc_airway = acc_airway.cuda(args.rank)

            if args.distributed:
                acc_list = distributed_all_gather([acc], out_numpy=True, is_valid=idx < loader.sampler.valid_length)
                avg_acc = np.mean([np.nanmean(l) for l in acc_list])

            else:
                acc_list = acc.detach().cpu().numpy()
                avg_acc = np.mean([np.nanmean(l) for l in acc_list])

                acc_list_airway = acc_airway.detach().cpu().numpy()
                avg_acc_airway = np.mean([np.nanmean(l) for l in acc_list_airway])

            if args.rank == 0:
                print(
                    "Val {}/{} {}/{}".format(epoch, args.max_epochs, idx, len(loader)),
                    "vessel acc", avg_acc,
                    "airway acc", avg_acc_airway,
                    "time {:.2f}s".format(time.time() - start_time),
                )
            start_time = time.time()
    return avg_acc, avg_acc_airway

def test_epoch(model, loader, epoch, acc_func, args, model_inferer=None, post_label=None, post_pred=None):
    model.eval()
    # model.val = True########################################################################################wingsnet
    start_time = time.time()
    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            if isinstance(batch_data, list):
                data, target, target_airway = batch_data
            else:
                data, target, target_airway = batch_data["image"], batch_data["label"], batch_data["airwaylabel"]
            data, target, target_airway = data.cuda(args.rank), target.cuda(args.rank), target_airway.cuda(args.rank)
            with autocast(enabled=args.amp):
                if model_inferer is not None:
                    logits, logits_airway = model_inferer(data)
                else:
                    logits, logits_airway = model(data)

            if not logits.is_cuda:
                target = target.cpu()
                target_airway = target_airway.cpu()

            val_labels_list = decollate_batch(target)
            val_labels_convert = [post_label(val_label_tensor) for val_label_tensor in val_labels_list]
            val_outputs_list = decollate_batch(logits)
            val_output_convert = [post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list]
            acc = acc_func(y_pred=val_output_convert, y=val_labels_convert)

            val_labels_list_airway = decollate_batch(target_airway)
            val_labels_convert_airway = [post_label(val_label_tensor_airway) for val_label_tensor_airway in val_labels_list_airway]
            val_outputs_list_airway = decollate_batch(logits_airway)
            val_output_convert_airway = [post_pred(val_pred_tensor_airway) for val_pred_tensor_airway in val_outputs_list_airway]
            acc_airway = acc_func(y_pred=val_output_convert_airway, y=val_labels_convert_airway)


            # acc = dice(val_output_convert, val_labels_convert)
            acc = acc.cuda(args.rank)
            acc_airway = acc_airway.cuda(args.rank)

            if args.distributed:
                acc_list = distributed_all_gather([acc], out_numpy=True, is_valid=idx < loader.sampler.valid_length)
                avg_acc = np.mean([np.nanmean(l) for l in acc_list])

            else:
                acc_list = acc.detach().cpu().numpy()
                avg_acc = np.mean([np.nanmean(l) for l in acc_list])

                acc_list_airway = acc_airway.detach().cpu().numpy()
                avg_acc_airway = np.mean([np.nanmean(l) for l in acc_list_airway])

            if args.rank == 0:
                print(
                    "Test {}/{} {}/{}".format(epoch, args.max_epochs, idx, len(loader)),
                    "vessel acc", avg_acc,
                    "airway acc", avg_acc_airway,
                    "time {:.2f}s".format(time.time() - start_time),
                )
            start_time = time.time()
    return avg_acc, avg_acc_airway


def save_checkpoint(model, epoch, args, filename="model.pt", best_acc=0, optimizer=None, scheduler=None):
    state_dict = model.state_dict() if not args.distributed else model.module.state_dict()
    save_dict = {"epoch": epoch, "best_acc": best_acc, "state_dict": state_dict}
    if optimizer is not None:
        save_dict["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        save_dict["scheduler"] = scheduler.state_dict()
    filename = os.path.join(args.logdir, filename)
    torch.save(save_dict, filename)
    print("Saving checkpoint", filename)

def save_checkpoint_test(model, epoch, args, filename="test_model.pt", best_acc=0, optimizer=None, scheduler=None):
    state_dict = model.state_dict() if not args.distributed else model.module.state_dict()
    save_dict = {"epoch": epoch, "best_acc": best_acc, "state_dict": state_dict}
    if optimizer is not None:
        save_dict["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        save_dict["scheduler"] = scheduler.state_dict()
    filename = os.path.join(args.logdir, filename)
    torch.save(save_dict, filename)
    print("Saving checkpoint", filename)

def Tversky_loss(pred, target):
    smooth = 1.0
    alpha = 0.05
    beta = 1 - alpha
    intersection = (pred*target).sum()
    FP = (pred*(1-target)).sum()
    FN = ((1-pred)*target).sum()
    return 1-(intersection + smooth)/(intersection + alpha*FP + beta*FN + smooth)

def run_training(
    model,
    train_loader,
    val_loader,
    test_loader,
    optimizer,
    loss_func,
    acc_func,
    args,
    model_inferer=None,
    scheduler=None,
    start_epoch=0,
    post_label=None,
    post_pred=None,
):
    writer = None
    if args.logdir is not None and args.rank == 0:
        writer = SummaryWriter(log_dir=args.logdir)
        if args.rank == 0:
            print("Writing Tensorboard logs to ", args.logdir)
    scaler = None
    if args.amp:
        scaler = GradScaler()
    val_acc_max = 0.0    ############################################################################################################################################
    test_acc_max = 0.0
    val_epoch_max = 0
    test_epoch_max = 0
    for epoch in range(start_epoch, args.max_epochs):
        if args.distributed:
            train_loader.sampler.set_epoch(epoch)

            torch.distributed.barrier()
        print(args.rank, time.ctime(), "Epoch:", epoch)
        epoch_time = time.time()
        train_loss, train_loss_vessel, train_loss_airway = train_epoch(
            model, train_loader, optimizer, scaler=scaler, epoch=epoch, loss_func=loss_func, args=args
        )
        if args.rank == 0:
            print(
                "Final training  {}/{}".format(epoch, args.max_epochs - 1),
                "Total loss: {:.4f}".format(train_loss),
                "Vessel loss: {:.4f}".format(train_loss_vessel),
                "Airway loss: {:.4f}".format(train_loss_airway),
                "time {:.2f}s".format(time.time() - epoch_time),
            )
        if args.rank == 0 and writer is not None:
            writer.add_scalar("train_loss", train_loss, epoch)
        b_new_best = False
        a_new_best = False

        if (epoch + 1) % args.val_every == 0:
            if args.distributed:
                torch.distributed.barrier()
            epoch_time = time.time()

            val_avg_acc, val_avg_acc_airway = val_epoch(
                model,
                val_loader,
                epoch=epoch,
                acc_func=acc_func,
                model_inferer=model_inferer,
                args=args,
                post_label=post_label,
                post_pred=post_pred,
            )
            if args.rank == 0:
                print(
                    "Final validation  {}/{}".format(epoch, args.max_epochs - 1),
                    "vessel acc",val_avg_acc,
                    "airway acc", val_avg_acc_airway,
                    "time {:.2f}s".format(time.time() - epoch_time),
                )
                if writer is not None:
                    writer.add_scalar("val_acc", val_avg_acc, epoch)


                if val_avg_acc > val_acc_max:
                    print("new best ({:.6f} --> {:.6f}). ".format(val_acc_max, val_avg_acc))
                    val_acc_max = val_avg_acc
                    val_epoch_max = epoch + 1
                    b_new_best = True
                    if args.rank == 0 and args.logdir is not None and args.save_checkpoint:
                        save_checkpoint(
                            model, epoch, args, best_acc=val_acc_max, optimizer=optimizer, scheduler=scheduler
                        )

            if args.rank == 0 and args.logdir is not None and args.save_checkpoint:
                save_checkpoint(model, epoch, args, best_acc=val_acc_max, filename="model_final.pt")
                if b_new_best:
                    print("Copying to model.pt new best model!!!!")
                    shutil.copyfile(os.path.join(args.logdir, "model_final.pt"), os.path.join(args.logdir, "model.pt"))
        if scheduler is not None:
            scheduler.step()

    print("Training Finished !, Best Accuracy: ", val_acc_max)
    print("Training Finished !, Best Epoch: ", val_epoch_max)
    return val_acc_max
