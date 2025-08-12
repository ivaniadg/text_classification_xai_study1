from utils import reorder_data
import json


colors = ['#27AEEF', '#87BC45', '#EF9B20', '#EDE15B', '#EA5545']
color_names = ['blue', 'green', 'orange', 'yellow', 'red']
classes = ['systematic-review', 'broad-synthesis',  'primary-rct', 'primary-not-rct', 'excluded']
classes2id = {c: i for i, c in enumerate(classes)}
classes_dict = [{"name": c,
                 "id_": c.replace('-', '_') + '_id',
                 'color_pill': color_names[i],
                 "color": colors[i]} for i, c in enumerate(classes)]
negative_min_color = "#A9A9A9"
N_groups = 6

classes_in = ['broad-synthesis', 'excluded', 'primary-rct', 'primary-not-rct', 'systematic-review']

with open('all_data.json') as f:
    all_data = reorder_data(json.load(f), classes_in, classes)


def get_variables(strategy, data_type, fi, doc_id):
    article = all_data[doc_id]
    variables = transform_display_variables(strategy, article)
    if strategy == "text":
        variables['explanation'] = transform_feature_importance(strategy, data_type, article, fi)
    else:
        variables['feature_importances'] = transform_feature_importance(strategy, data_type, article, fi)
    return variables


def _negative_to_zero_array(feature_importances):
    def __negative_to_zero_array(_feature_importances):
        return [fi if fi >= 0 else 0 for fi in _feature_importances]
    if isinstance(feature_importances[0], list):
        return [__negative_to_zero_array(fis) for fis in feature_importances]
    return __negative_to_zero_array(feature_importances)


def transform_feature_importance(strategy, data_type, article, feature_importance_type):
    if strategy == "more_than_one_group":
        feature_importances = article[feature_importance_type]
    elif strategy == "text":
        return article['llm'][data_type][feature_importance_type]

    elif data_type == "only_positive":
        if strategy == "more_than_one_class":
            feature_importances = {k: {'tokens': v['tokens'], 'attributions':
                _negative_to_zero_array( v['attributions'])}
                                   for k, v in article[feature_importance_type].items()}

        elif strategy == "one_class":
            feature_importances = {k: {'tokens': v['tokens'],
                                       'attributions': _negative_to_zero_array(v['attributions'][classes2id[article['prediction']]])}
                                   for k, v in article[feature_importance_type].items()}

    elif data_type == "all":
        if strategy == "more_than_one_class":
            feature_importances = article[feature_importance_type]
        elif strategy == "one_class":
            feature_importances = {k: {'tokens': v['tokens'],
                                       'attributions': v['attributions'][classes2id[article['prediction']]]}
                                   for k, v in article[feature_importance_type].items()}

    else:
        raise ValueError("Unknown strategy")

    return feature_importances


def transform_display_variables(strategy, article):
    text = article['tokens']
    prediction = article['prediction']
    data = dict(prediction=prediction, text=text, title=article['title'], abstract=article["abstract"])
    if strategy == "one_class":
        data.update(dict(class_=get_class_info(prediction)))

    elif strategy == "more_than_one_class":
        data.update(dict(classes=[{**c,
                                   'active': c['name'] == prediction} for c in classes_dict]))

    elif strategy == "more_than_one_group":
        prediction_info = get_class_info(prediction)
        data.update(dict( prediction_color=prediction_info['color'],
                    groups=[{"name": f"Group {i + 1}",
                               "id_": f"group-{i + 1}-id",
                               'color_pill': prediction_info['color_pill'],
                               "color": prediction_info['color']} for i in range(N_groups)]))


    return data

def get_class_info(class_):
    return classes_dict[classes2id[class_]]
