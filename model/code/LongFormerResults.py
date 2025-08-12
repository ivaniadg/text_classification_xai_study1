#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from scipy.stats import bootstrap

# In[2]:


data = np.load("data/results/longformer/labels_predictions_validation.npz")


# In[6]:


list(data.keys())


# In[9]:


labels = data['labels']
predictions = data['predictions']


# In[12]:


labels_ = np.argmax(labels, axis=1)
predictions_ = np.argmax(predictions, axis=1)


# In[5]:


def func(y_true, y_pred, *args, **kwargs):
    # print(d)
    # y_true = d[:, 0]
    # y_pred = d[:, 1]
    print(y_true.shape, y_pred.shape)
    r = f1_score(y_true, y_pred, average='micro')
    return [r]


# In[13]:


r = bootstrap((labels_, predictions_), func, confidence_level=0.95,
                random_state=2548, n_resamples=1001, method='basic', vectorized=False, paired=True)

print(r)
print(r.standard_error, r.confidence_interval)