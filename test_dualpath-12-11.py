import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import SimpleITK as sitk
import argparse
import os
from torchsummary import summary
import numpy as np
import torch
from networks.unter import UNETR, UNETR_dualpath, UNETR_UniSeg_dualpath
from networks.Promptunetr import UNETR_Prompt, UNETR_AVIT, UNETR_PGT, UNETR_AVIT_dualpath, UNETR_PGT_dualpath
from networks.Promptunter_dualpath import UNETR_Prompt_dualpath,UNETR_Prompt_dualpath_adapter_airway,UNETR_Prompt_dualpath_dconv_airway, \
    UNETR_Prompt_dualpath_airway,UNETR_Prompt_dualpath_dconv,UNETR_Prompt_light,PTNet

from networks.Universal_model import Universal_model_dualpath
from networks.Promptunetr import UNETR_Prompt
from networks.pvsvas import pvsvasUNet3D,pvsvasUNet3D_dualpath
from networks.er_net import ER_Net,ER_Net_dualpath
from networks.cs_net import CS_Net
from networks.nnformer import nnFormer_new, nnFormer_new_dualpath
from networks.wings_net import WingsNet, WingsNet_dualpath
from networks.unet3d import UNet3D, UNet3D_dualpath
from networks.build_vista3d import vista_model_registry
from trainer import dice, f1_score, hausdorff_distance, intersection_over_union, mean_squared_error
from utils.data_utils_dualpath import get_loader
from monai.inferers import sliding_window_inference

parser = argparse.ArgumentParser(description="UNETR segmentation pipeline")
parser.add_argument(
    "--pretrained_dir", default="/UNETR_R1/runs/unetr_test/", type=str, help="pretrained checkpoint directory"
)
parser.add_argument("--data_dir", default="./dataset/dataset1/", type=str, help="dataset directory")
parser.add_argument("--json_list", default="dataset_vessel.json", type=str, help="dataset json file")
# parser.add_argument(
#     "--pretrained_model_name", default="UNETR_model_best_acc.pth", type=str, help="pretrained model name"
# )
parser.add_argument(
    "--pretrained_model_name", default="F:/UNETR_R1/runs/unetr_test/model_final.pt", type=str, help="pretrained model name"
)
parser.add_argument(
    "--saved_checkpoint", default="ckpt", type=str, help="Supports torchscript or ckpt pretrained checkpoint type"
)
parser.add_argument("--mlp_dim", default=3072, type=int, help="mlp dimention in ViT encoder")
parser.add_argument("--hidden_size", default=768, type=int, help="hidden size dimention in ViT encoder")
parser.add_argument("--feature_size", default=16, type=int, help="feature size dimention")
parser.add_argument("--infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
parser.add_argument("--in_channels", default=1, type=int, help="number of input channels")
parser.add_argument("--out_channels", default=2, type=int, help="number of output channels")
parser.add_argument("--num_heads", default=12, type=int, help="number of attention heads in ViT encoder")
parser.add_argument("--res_block", action="store_true", help="use residual blocks")
parser.add_argument("--conv_block", action="store_true", help="use conv blocks")
parser.add_argument("--a_min", default=-950.0, type=float, help="a_min in ScaleIntensityRanged")#類似窗寬窗位
parser.add_argument("--a_max", default=250.0, type=float, help="a_max in ScaleIntensityRanged")
parser.add_argument("--b_min", default=0.0, type=float, help="b_min in ScaleIntensityRanged")
parser.add_argument("--b_max", default=1.0, type=float, help="b_max in ScaleIntensityRanged")#缩放到0-1之间
parser.add_argument("--space_x", default=1.0, type=float, help="spacing in x direction")#spacing
parser.add_argument("--space_y", default=1.0, type=float, help="spacing in y direction")
parser.add_argument("--space_z", default=1.0, type=float, help="spacing in z direction")
parser.add_argument("--roi_x", default=96, type=int, help="roi size in x direction")
parser.add_argument("--roi_y", default=96, type=int, help="roi size in y direction")
parser.add_argument("--roi_z", default=96, type=int, help="roi size in z direction")
parser.add_argument("--dropout_rate", default=0.0, type=float, help="dropout rate")
parser.add_argument("--distributed", action="store_true", help="start distributed training")
parser.add_argument("--workers", default=0, type=int, help="number of workers")
parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float, help="RandRotate90d aug probability")
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="RandScaleIntensityd aug probability")
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="RandShiftIntensityd aug probability")
parser.add_argument("--pos_embed", default="perceptron", type=str, help="type of position embedding")
parser.add_argument("--norm_name", default="instance", type=str, help="normalization layer type in decoder")


def main():
    args = parser.parse_args()
    args.test_mode = True
    val_loader = get_loader(args)#
    pretrained_dir = args.pretrained_dir
    model_name = args.pretrained_model_name
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained_pth = os.path.join(pretrained_dir, model_name)
    if args.saved_checkpoint == "torchscript":
        model = torch.jit.load(pretrained_pth)
    elif args.saved_checkpoint == "ckpt":
        # model = UNETR(
        #     in_channels=args.in_channels,
        #     out_channels=args.out_channels,
        #     img_size=(args.roi_x, args.roi_y, args.roi_z),
        #     feature_size=args.feature_size,
        #     hidden_size=args.hidden_size,
        #     mlp_dim=args.mlp_dim,
        #     num_heads=args.num_heads,
        #     pos_embed=args.pos_embed,
        #     norm_name=args.norm_name,
        #     conv_block=True,
        #     res_block=True,
        #     dropout_rate=args.dropout_rate,
        # )
        model = UNETR(
            in_channels=1,
            out_channels=14,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=True,
            res_block=True,
            dropout_rate=0.0)
        model = UNETR_Prompt_dualpath(
            device=device,
            in_channels=1,
            out_channels=2,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=True,
            res_block=True,
            dropout_rate=0.0)

        model = UNETR_Prompt_dualpath_airway(
            device=device,
            in_channels=1,
            out_channels=2,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=True,
            res_block=True,
            dropout_rate=0.0
        )
        model = UNETR_Prompt_dualpath_dconv_airway(
            device=device,
            in_channels=1,
            out_channels=2,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=True,
            res_block=True,
            dropout_rate=0.0
        )
        # model = pvsvasUNet3D()
        # model = ER_Net()
        # model = CS_Net()
        # model = nnFormer()
        # model = WingsNet()
        # model = UNet3D()
        # model = vista_model_registry["vista3d_segresnet_ours"]()

        model = UNet3D_dualpath()
        model = nnFormer_new_dualpath()
        model = UNETR_dualpath(
            in_channels=1,
            out_channels=2,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=True,
            res_block=True,
            dropout_rate=0.0)
        model = Universal_model_dualpath()
        model = vista_model_registry["vista3d_segresnet_dualpath"]()
        model = WingsNet_dualpath()
        model = ER_Net_dualpath()
        model = pvsvasUNet3D_dualpath()
        model = UNETR_AVIT_dualpath(
            in_channels=1,
            out_channels=2,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=False,
            res_block=False,
            dropout_rate=0.0)
        model = UNETR_PGT_dualpath(
            in_channels=1,
            out_channels=2,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=True,
            res_block=True,
            dropout_rate=0.0)
        model = UNETR_UniSeg_dualpath(
            in_channels=1,
            out_channels=2,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=False,
            res_block=False,
            dropout_rate=0.0)
        model = UNETR_Prompt_light(
            in_channels=1,
            out_channels=2,
            img_size=(96, 96, 96),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed='perceptron',
            norm_name='instance',
            conv_block=False,
            res_block=False,
            dropout_rate=0.0)
        #------------------------
        # model_dict = torch.load(pretrained_pth)
        # model.load_state_dict(model_dict.get('state_dict'))#
        # ------------------------
        # model.load_state_dict(model_dict.state_dict())#unter

        model_dict = torch.load(pretrained_pth)
        # model.load_state_dict(model_dict.get('state_dict'))#
        state_dict = model_dict.get('state_dict')
        # 删除与 FLOPs 统计相关的键
        state_dict = {k: v for k, v in state_dict.items() if not any(x in k for x in ['total_ops', 'total_params'])}
        model.load_state_dict(state_dict)
        # model.load_state_dict(model_dict.state_dict())#unter
    model.eval()
    model.to(device)
    model.val = True##################################################################################################wingsnet

    with torch.no_grad():
        dice_list_case = []
        f1_list_case = []
        precision_list_case = []
        recall_list_case = []
        hausdorff_list_case = []
        iou_list_case = []
        mse_list_case = []

        dice_list_case_airway = []
        f1_list_case_airway = []
        precision_list_case_airway = []
        recall_list_case_airway = []
        hausdorff_list_case_airway = []
        iou_list_case_airway = []
        mse_list_case_airway = []
        # for i, batch in enumerate(val_loader):
        #     val_inputs, val_labels_vessel, val_labels_airway = (batch["image"].cuda(), batch["label"].cuda(), batch["airwaylabel"].cuda())
        #     img_name = batch["image_meta_dict"]["filename_or_obj"][0].split("/")[-1]
        #     print("Inference on case {}".format(img_name))
        for i, batch in enumerate(val_loader):#monai=1.3.2
            val_inputs = batch["image"].cuda()
            val_labels_vessel = batch["label"].cuda()
            val_labels_airway = batch["airwaylabel"].cuda()
            # 从 MetaTensor.meta 提取
            img_meta = batch["image"].meta
            img_name = os.path.basename(str(img_meta["filename_or_obj"]))
            img_name = img_name[:-9]  # 去掉最后9个字符
            print("Inference on case {}".format(img_name))


            val_outputs_vessel, val_outputs_airway = sliding_window_inference(val_inputs, (96, 96, 96), 1, model, overlap=args.infer_overlap)
            val_outputs_vessel = torch.softmax(val_outputs_vessel, 1).cpu().numpy()
            val_outputs_airway = torch.softmax(val_outputs_airway, 1).cpu().numpy()
            val_outputs_vessel = np.argmax(val_outputs_vessel, axis=1).astype(np.uint8)
            val_outputs_airway = np.argmax(val_outputs_airway, axis=1).astype(np.uint8)
            val_labels_vessel = val_labels_vessel.cpu().numpy()[:, 0, :, :, :]
            val_labels_airway = val_labels_airway.cpu().numpy()[:, 0, :, :, :]

            # gt_vessel = sitk.GetImageFromArray(np.squeeze(val_labels_vessel))
            # gt_airway = sitk.GetImageFromArray(np.squeeze(val_labels_airway))
            # pre_vessel = sitk.GetImageFromArray(np.squeeze(val_outputs_vessel))
            # pre_airway = sitk.GetImageFromArray(np.squeeze(val_outputs_airway))
            # image = sitk.GetImageFromArray(np.squeeze(val_inputs.cpu().numpy()))

            # sitk.WriteImage(gt_vessel, 'F:/UNETR_R1/Visualization/20%/ours_5_fold_v1/' + img_name + '_vessel_gt.nii.gz')
            # sitk.WriteImage(pre_vessel, 'F:/UNETR_R1/Visualization/20%/ours_5_fold_v1/' + img_name + '_vessel_pre.nii.gz')
            # sitk.WriteImage(gt_airway, 'F:/UNETR_R1/Visualization/20%/ours_5_fold_v1/' + img_name + '_airway_gt.nii.gz')
            # sitk.WriteImage(pre_airway, 'F:/UNETR_R1/Visualization/20%/ours_5_fold_v1/' + img_name + '_airway_pre.nii.gz')
            # sitk.WriteImage(image, 'F:/UNETR_R1/Visualization/20%/ours_5_fold_v1/' + img_name + '_scan.nii.gz')

            #f1_score, hausdorff_distance, intersection_over_union
            dice_list_sub = []
            f1_score_list_sub = []
            recall_score_list_sub = []
            precision_score_list_sub = []
            hausdorff_list_sub = []
            iou_list_sub = []
            mse_list_sub = []

            dice_list_sub_airway = []
            f1_score_list_sub_airway = []
            recall_score_list_sub_airway = []
            precision_score_list_sub_airway = []
            hausdorff_list_sub_airway = []
            iou_list_sub_airway = []
            mse_list_sub_airway = []
            for i in range(1, 2):
                organ_Dice = dice(val_outputs_vessel[0] == i, val_labels_vessel[0] == i)
                organ_F1, organ_precision, organ_recall = f1_score(val_outputs_vessel[0] == i, val_labels_vessel[0] == i)
                organ_Hausdorff = hausdorff_distance(val_outputs_vessel[0] == i, val_labels_vessel[0] == i)
                organ_IOU = intersection_over_union(val_outputs_vessel[0] == i, val_labels_vessel[0] == i)
                organ_MSE = mean_squared_error(val_outputs_vessel[0] == i, val_labels_vessel[0] == i)

                dice_list_sub.append(organ_Dice)
                f1_score_list_sub.append(organ_F1)
                precision_score_list_sub.append(organ_precision)
                recall_score_list_sub.append(organ_recall)
                hausdorff_list_sub.append(organ_Hausdorff)
                iou_list_sub.append(organ_IOU)
                mse_list_sub.append(organ_MSE)

                organ_Dice_airway = dice(val_outputs_airway[0] == i, val_labels_airway[0] == i)
                organ_F1_airway, organ_precision_airway, organ_recall_airway = f1_score(val_outputs_airway[0] == i,
                                                                   val_labels_airway[0] == i)
                organ_Hausdorff_airway = hausdorff_distance(val_outputs_airway[0] == i, val_labels_airway[0] == i)
                organ_IOU_airway = intersection_over_union(val_outputs_airway[0] == i, val_labels_airway[0] == i)
                organ_MSE_airway = mean_squared_error(val_outputs_airway[0] == i, val_labels_airway[0] == i)

                dice_list_sub_airway.append(organ_Dice_airway)
                f1_score_list_sub_airway.append(organ_F1_airway)
                precision_score_list_sub_airway.append(organ_precision_airway)
                recall_score_list_sub_airway.append(organ_recall_airway)
                hausdorff_list_sub_airway.append(organ_Hausdorff_airway)
                iou_list_sub_airway.append(organ_IOU_airway)
                mse_list_sub_airway.append(organ_MSE_airway)

            mean_dice = np.mean(dice_list_sub)
            mean_f1_score = np.mean(f1_score_list_sub)
            mean_precision_score = np.mean(precision_score_list_sub)
            mean_recall_score = np.mean(recall_score_list_sub)
            mean_hausdorff = np.mean(hausdorff_list_sub)
            mean_iou = np.mean(iou_list_sub)
            mean_mse = np.mean(mse_list_sub)

            mean_dice_airway = np.mean(dice_list_sub_airway)
            mean_f1_score_airway = np.mean(f1_score_list_sub_airway)
            mean_precision_score_airway = np.mean(precision_score_list_sub_airway)
            mean_recall_score_airway = np.mean(recall_score_list_sub_airway)
            mean_hausdorff_airway = np.mean(hausdorff_list_sub_airway)
            mean_iou_airway = np.mean(iou_list_sub_airway)
            mean_mse_airway = np.mean(mse_list_sub_airway)

            print("Dice: {}".format(mean_dice))
            print("F1: {}".format(mean_f1_score))
            print("Precision: {}".format(mean_precision_score))
            print("Recall: {}".format(mean_recall_score))
            print("Hausdorff: {}".format(mean_hausdorff))
            print("IOU: {}".format(mean_iou))
            print("MSE: {}".format(mean_mse))

            dice_list_case.append(mean_dice)
            f1_list_case.append(mean_f1_score)
            precision_list_case.append(mean_precision_score)
            recall_list_case.append(mean_recall_score)
            hausdorff_list_case.append(mean_hausdorff)
            iou_list_case.append(mean_iou)
            mse_list_case.append(mean_mse)

            print("Dice_airway: {}".format(mean_dice_airway))
            print("F1_airway: {}".format(mean_f1_score_airway))
            print("Precision_airway: {}".format(mean_precision_score_airway))
            print("Recall_airway: {}".format(mean_recall_score_airway))
            print("Hausdorff_airway: {}".format(mean_hausdorff_airway))
            print("IOU_airway: {}".format(mean_iou_airway))
            print("MSE_airway: {}".format(mean_mse_airway))

            dice_list_case_airway.append(mean_dice_airway)
            f1_list_case_airway.append(mean_f1_score_airway)
            precision_list_case_airway.append(mean_precision_score_airway)
            recall_list_case_airway.append(mean_recall_score_airway)
            hausdorff_list_case_airway.append(mean_hausdorff_airway)
            iou_list_case_airway.append(mean_iou_airway)
            mse_list_case_airway.append(mean_mse_airway)


        print("Overall Mean Dice: {}".format(np.mean(dice_list_case)))
        print("Overall STD Dice: {}".format(np.std(dice_list_case)))

        print("Overall Mean Ori F1: {}".format(np.mean(f1_list_case)))
        print("Overall STD Ori F1: {}".format(np.std(f1_list_case)))

        print("Overall Mean Precision: {}".format(np.mean(precision_list_case)))
        print("Overall STD Precision: {}".format(np.std(precision_list_case)))

        print("Overall Mean Recall: {}".format(np.mean(recall_list_case)))
        print("Overall STD Recall: {}".format(np.std(recall_list_case)))

        print("Overall Mean Hausdorff: {}".format(np.mean(hausdorff_list_case)))
        print("Overall STD Hausdorff: {}".format(np.std(hausdorff_list_case)))

        print("Overall Mean IOU: {}".format(np.mean(iou_list_case)))
        print("Overall STD IOU: {}".format(np.std(iou_list_case)))

        print("Overall Mean MSE: {}".format(np.mean(mse_list_case)))
        print("Overall STD MSE: {}".format(np.std(mse_list_case)))

        print("Overall Mean Dice_airway: {}".format(np.mean(dice_list_case_airway)))
        print("Overall STD Dice_airway: {}".format(np.std(dice_list_case_airway)))

        print("Overall Mean Ori F1_airway: {}".format(np.mean(f1_list_case_airway)))
        print("Overall STD Ori F1_airway: {}".format(np.std(f1_list_case_airway)))

        print("Overall Mean Precision_airway: {}".format(np.mean(precision_list_case_airway)))
        print("Overall STD Precision_airway: {}".format(np.std(precision_list_case_airway)))

        print("Overall Mean Recall_airway: {}".format(np.mean(recall_list_case_airway)))
        print("Overall STD Recall_airway: {}".format(np.std(recall_list_case_airway)))

        print("Overall Mean Hausdorff: {}".format(np.mean(hausdorff_list_case)))
        print("Overall STD Hausdorff: {}".format(np.std(hausdorff_list_case)))

        print("Overall Mean IOU_airway: {}".format(np.mean(iou_list_case_airway)))
        print("Overall STD IOU_airway: {}".format(np.std(iou_list_case_airway)))

        print("Overall Mean MSE_airway: {}".format(np.mean(mse_list_case_airway)))
        print("Overall STD MSE_airway: {}".format(np.std(mse_list_case_airway)))



if __name__ == "__main__":
    main()
