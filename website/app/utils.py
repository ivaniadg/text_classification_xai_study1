def reorder_fi(in_order, out_order, data):
    new_list = [None] * len(in_order)
    for i, c in enumerate(in_order):
        j = out_order.index(c)
        new_list[j] = data[i]
    return new_list


def reorder_data(all_data, in_order, out_order):
    new_data = {}
    for id_, article in all_data.items():
        new_data[id_] = {**article}
        for fi in ['shap', 'integrated_gradients']:
            new_data[id_][fi] = {k: {'tokens': v['tokens'],
                                     'attributions': reorder_fi(in_order, out_order, v['attributions'])}
                                      for k, v in article[fi].items()}

    return new_data