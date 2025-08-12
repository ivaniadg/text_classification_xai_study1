#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from torch.nn import BCEWithLogitsLoss
from transformers import LongformerModel, Trainer, TrainingArguments, AutoTokenizer, EvalPrediction
from transformers.models.longformer.modeling_longformer import LongformerPreTrainedModel, LongformerClassificationHead
from torch.utils.data import Dataset, DataLoader
import random
from pathlib import Path
import os
import logging
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score


# In[ ]:


class Epistemonikos(Dataset):
    def __init__(self, tokenizer, df):
        self.tokenizer = tokenizer
        self.df = df
        self.df['text'] = self.df['title'] + "\n" + self.df['abstract']
        del self.df['title']
        del self.df['abstract']
        self.text_column = 'text'
        # self.text_column = 'title'
        self.label_column = 'label'
        self.id_column = 'id_'
        
        self.classes = ['broad-synthesis', 'excluded', 'primary-rct', 'primary-not-rct', 'systematic-review']
        self.classes_dict = {c: i for i, c in enumerate(self.classes)}
        self.num_labels = len(self.classes)

    def __getitem__(self, index):
        item = self.df.loc[index, :]
        text = item[self.text_column]

        inputs = self.tokenizer.encode_plus(text,
                                       add_special_tokens=True,
                                       max_length=700,
                                       padding='max_length',
                                       return_attention_mask=True,
                                       truncation=True,
                                       return_tensors='pt')
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']

        labels_ = np.zeros(self.num_labels)
        labels_[self.classes_dict[item[self.label_column]]] = 1
        labels_ = torch.tensor(labels_, dtype=torch.float16)
        id_ = item[self.id_column]
        return {'input_ids': input_ids[0], 'attention_mask': attention_mask[0],
                'labels': labels_, 'id_': id_}

    def __len__(self):
        return len(self.df)

class LongformerForMultiLabelSequenceClassification(LongformerPreTrainedModel):
    """
    We instantiate a class of LongFormer adapted for a multilabel classification task.
    This instance takes the pooled output of the LongFormer based model and passes it through a
    classification head. We replace the traditional Cross Entropy loss with a BCE loss that generate probabilities
    for all the labels that we feed into the model.
    """

    def __init__(self, config, pos_weight=None):
        super(LongformerForMultiLabelSequenceClassification, self).__init__(config)
        self.num_labels = config.num_labels
        self.pos_weight = pos_weight
        self.longformer = LongformerModel(config)
        self.classifier = LongformerClassificationHead(config)
        self.init_weights()

    def forward(self, input_ids=None, attention_mask=None, global_attention_mask=None,
                token_type_ids=None, position_ids=None, labels=None):

        # create global attention on sequence, and a global attention token on the `s` token
        # the equivalent of the CLS token on BERT models
        if global_attention_mask is None:
            global_attention_mask = torch.zeros_like(input_ids)
            global_attention_mask[:, 0] = 1

        # pass arguments to job_55363100-longformer_base_multilabel_3048_2e5 model
        outputs = self.longformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids)

        # if specified the model can return a dict where each key corresponds to the output of a
        # LongformerPooler output class. In this case we take the last hidden state of the sequence
        # which will have the shape (batch_size, sequence_length, hidden_size).
        sequence_output = outputs['last_hidden_state']

        # pass the hidden states through the classifier to obtain the logits
        logits = self.classifier(sequence_output)
        outputs = (logits,) + outputs[2:]
        if labels is not None:
            loss_fct = BCEWithLogitsLoss(pos_weight=self.pos_weight)
            labels = labels.float()
            loss = loss_fct(logits.view(-1, self.num_labels),
                            labels.view(-1, self.num_labels))

            outputs = (loss,) + outputs

        return outputs

def multi_label_metric(
        predictions,
        references,
):
    sigmoid = torch.nn.Sigmoid()
    probs = sigmoid(torch.Tensor(predictions))
    y_pred = np.zeros(probs.shape)
    y_true = references
    y_pred[np.where(probs >= 0.5)] = 1
    f1_micro_average = f1_score(y_true=y_true, y_pred=y_pred, average='micro')
    roc_auc = roc_auc_score(y_true, y_pred, average='micro')
    accuracy = accuracy_score(y_true, y_pred)
    metrics = {'f1': f1_micro_average,
               'roc_auc': roc_auc,
               'accuracy': accuracy}
    return metrics


def compute_metrics(p: EvalPrediction):
    preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
    result = multi_label_metric(
        predictions=preds,
        references=p.label_ids
    )
    return result


if __name__ == "__main__":

    logging.basicConfig(format='%(asctime)s %(levelname)s:%(message)s', level=logging.DEBUG)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.backends.cudnn.deterministic = True
    random.seed(hash("setting random seeds") % 2 ** 32 - 1)
    np.random.seed(hash("improves reproducibility") % 2 ** 32 - 1)
    torch.manual_seed(hash("by removing stochasticity") % 2 ** 32 - 1)
    torch.cuda.manual_seed_all(hash("so runs are repeatable") % 2 ** 32 - 1)


    # In[ ]:


    VSC_DATA = Path(os.getenv("VSC_DATA")) / Path("PaperClassification/")

    logging.debug("Current folder {}".format(VSC_DATA))

    DATA_PATH = VSC_DATA / Path("data/")
    MODEL_PATH = VSC_DATA / Path("models/longformer_base_multilabel_3048_2e5")


    # In[ ]:


    logging.debug("Reading and splitting data")

    df = pd.read_csv(DATA_PATH / 'Epistemonikos_dataset.tsv', sep="\t")
    print(df.columns)
    df.dropna(subset = ['title', 'abstract', 'label'], inplace=True)

    # df = df.sample(frac=0.15, random_state=694)

    train, test = train_test_split(df, test_size=0.15, random_state=42)
    train, validation = train_test_split(train, test_size=0.177, random_state=42)

    logging.debug("Downloading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained('allenai/longformer_base_multilabel_3048_2e5-base-4096',
                                              padding='max_length',
                                              truncation=True,
                                              max_length=700)

    training_data = Epistemonikos(tokenizer, train.reset_index(drop=True))
    validation_data = Epistemonikos(tokenizer, validation.reset_index(drop=True))
    test_data = Epistemonikos(tokenizer, test.reset_index(drop=True))

    batch_size = 4
    dataloaders_dict = {'train': DataLoader(training_data, batch_size=batch_size, shuffle=True, num_workers=2),
                        'test': DataLoader(test_data, batch_size=batch_size, shuffle=True, num_workers=2),
                        'val': DataLoader(validation_data, batch_size=batch_size, shuffle=True, num_workers=2)
                        }

    dataset_sizes = {'train': len(training_data),
                     'val': len(validation_data),
                     'test': len(test_data),
                     }


    # In[ ]:


    model = LongformerForMultiLabelSequenceClassification.from_pretrained('allenai/longformer_base_multilabel_3048_2e5-base-4096',

                                                                          gradient_checkpointing=True, # Increase training_vsc speed
                                                                          attention_window=512,
                                                                          num_labels=5,
                                                                          cache_dir=MODEL_PATH,
                                                                          return_dict=True)

    training_args = TrainingArguments(
        output_dir=MODEL_PATH / 'cache',
        num_train_epochs=4,
        per_device_train_batch_size=32,
        gradient_accumulation_steps=64,
        per_device_eval_batch_size=16,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        disable_tqdm=False,
        load_best_model_at_end=True,
        warmup_steps=1500,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=8,
        fp16=True, # Increase training_vsc speeed
        logging_dir=MODEL_PATH / 'logs',
        dataloader_num_workers=0,
        run_name='longformer_multilabel_paper_trainer_3048_2e5a'
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=training_data,
        eval_dataset=validation_data,
        compute_metrics=compute_metrics,

    )


    # In[ ]:


    logging.debug(f"Device {device}")

    logging.debug(trainer.train())

    logging.debug(trainer.evaluate())


    trainer.model.save_pretrained(MODEL_PATH / 'longformer_base_multilabel_3048_2e5')
    tokenizer.save_pretrained(MODEL_PATH / 'longformer_base_multilabel_3048_2e5')


    # In[ ]:




